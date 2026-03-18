"""EXP-028: CNN+CNN ensemble — blend EXP-016 and EXP-019 predictions.

Both are CNN-based with global sigma, but different architectures:
- EXP-016: 1-channel, 64ch, 4-block, 3 models, δ prediction
- EXP-019: 3-channel, 96ch, 6-block, 5 models, δ prediction + rich meta

Blend their point predictions, then apply global sigma calibration.
"""
import sys, math
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from src.data import load_train, load_eval, get_observed, ANCHORS, N_BINS
from src.fast_knn import truncnorm_pmf_batch, compute_nll, DEVICE
from src.submit import make_submission

SEQ_LEN   = 50
ANCHORS_f = ANCHORS.astype(np.float32)

# ── EXP-016 architecture ──
class ResBlock016(nn.Module):
    def __init__(self, ch, k=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch))
    def forward(self, x): return torch.relu(self.net(x) + x)

class CurveNet016(nn.Module):
    def __init__(self, n_learners=12, emb_dim=16, ch=64):
        super().__init__()
        self.emb  = nn.Embedding(n_learners, emb_dim)
        self.stem = nn.Sequential(nn.Conv1d(1, ch, 5, padding=2), nn.BatchNorm1d(ch), nn.ReLU())
        self.body = nn.Sequential(ResBlock016(ch), ResBlock016(ch), ResBlock016(ch), ResBlock016(ch))
        self.pool = nn.AdaptiveAvgPool1d(8)
        self.head = nn.Sequential(
            nn.Linear(ch*8 + emb_dim + 2, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.05),
            nn.Linear(128, 1))
    def forward(self, seq, lid, meta):
        x = self.stem(seq.unsqueeze(1)); x = self.body(x); x = self.pool(x).flatten(1)
        return self.head(torch.cat([x, self.emb(lid), meta[:,1:]], 1)).squeeze(1)

# ── EXP-019 architecture ──
META_DIM = 7
class ResBlock019(nn.Module):
    def __init__(self, ch, k=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch))
    def forward(self, x): return torch.relu(self.net(x) + x)

class CurveNet019(nn.Module):
    SIGMA_SAFE = 0.025
    def __init__(self, n_learners=12, emb_dim=16, ch=96):
        super().__init__()
        self.emb  = nn.Embedding(n_learners, emb_dim)
        self.stem = nn.Sequential(nn.Conv1d(3, ch, 5, padding=2), nn.BatchNorm1d(ch), nn.ReLU())
        self.body = nn.Sequential(*[ResBlock019(ch) for _ in range(6)])
        self.pool = nn.AdaptiveAvgPool1d(8)
        head_in = ch * 8 + emb_dim + (META_DIM - 1)
        self.loc_head = nn.Sequential(
            nn.Linear(head_in, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.05),
            nn.Linear(128, 1))
        self.sig_head = nn.Sequential(
            nn.Linear(head_in, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1))
        self.sig_head[-1].bias.data.fill_(math.log(0.015))
    def forward(self, seq, lid, meta):
        x = self.stem(seq); x = self.body(x); x = self.pool(x).flatten(1)
        feat = torch.cat([x, self.emb(lid), meta[:, 1:]], 1)
        return self.loc_head(feat).squeeze(1), None

# ── Load models ──
print("Loading EXP-016...")
ckpt016 = torch.load("experiments/exp016_ensemble.pt", map_location=DEVICE, weights_only=False)
models_016 = []
for state in ckpt016["states"]:
    m = CurveNet016().to(DEVICE); m.load_state_dict(state); m.eval()
    models_016.append(m)
print(f"  {len(models_016)} models")

print("Loading EXP-019...")
ckpt019 = torch.load("experiments/exp019_model.pt", map_location=DEVICE, weights_only=False)
models_019 = []
for state in ckpt019["states"]:
    m = CurveNet019().to(DEVICE); m.load_state_dict(state, strict=False); m.eval()
    models_019.append(m)
print(f"  {len(models_019)} models")

# ── Local evaluation on test split ──
data, learner = load_train()
rng = np.random.default_rng(42)
train_idx, cal_idx, test_idx = [], [], []
for lid in range(12):
    mask = np.where(learner == lid)[0]
    perm = rng.permutation(mask)
    n = len(perm); nt = int(n * 0.15)
    test_idx.extend(perm[:nt]); cal_idx.extend(perm[nt:2*nt]); train_idx.extend(perm[2*nt:])
cal_idx, test_idx = np.array(cal_idx), np.array(test_idx)

def build_tasks(indices):
    tasks = []
    for i in indices:
        curve = data[i]; valid = np.where(~np.isnan(curve))[0]
        if len(valid) < 17: continue
        kept = valid[:-16]; ti = kept[-1] + 16
        if ti >= 137 or np.isnan(curve[ti]): continue
        tasks.append((i, kept, curve[kept].astype(np.float32), ti, float(curve[ti]), int(learner[i])))
    return tasks

cal_tasks = build_tasks(cal_idx)
test_tasks = build_tasks(test_idx)
print(f"Cal tasks: {len(cal_tasks)}, Test tasks: {len(test_tasks)}")

def predict_016(tasks):
    seqs, metas, lvs = [], [], []
    for ci, kept, kv, ti, tgt, lid in tasks:
        n = len(kv)
        raw = kv[-SEQ_LEN:] if n >= SEQ_LEN else np.concatenate([np.full(SEQ_LEN-n, kv[0], np.float32), kv])
        seqs.append(raw)
        metas.append([lid, min(n,50)/50.0, float(ANCHORS_f[kept[-1]])/10000.0])
        lvs.append(float(raw[-1]))
    seqs_t = torch.from_numpy(np.stack(seqs)).to(DEVICE)
    meta_t = torch.from_numpy(np.array(metas, np.float32)).to(DEVICE)
    lid_t = meta_t[:,0].long()
    lv_t = torch.tensor(lvs, dtype=torch.float32, device=DEVICE)
    with torch.no_grad():
        delta = torch.stack([m(seqs_t, lid_t, meta_t) for m in models_016]).mean(0)
    return (lv_t + delta).clamp(0, 1)

def predict_019(tasks):
    seqs, metas, lvs = [], [], []
    for ci, kept, kv, ti, tgt, lid in tasks:
        n = len(kv)
        raw = kv[-SEQ_LEN:] if n >= SEQ_LEN else np.concatenate([np.full(SEQ_LEN-n, kv[0], np.float32), kv])
        diff_ch = np.concatenate([[0.0], np.diff(raw)]).astype(np.float32)
        first_v = max(float(raw[0]), 0.001)
        log_rel = np.log(np.maximum(raw, 0.001) / first_v).astype(np.float32)
        seqs.append(np.stack([raw, diff_ch, log_rel], axis=0))
        last_val = float(raw[-1])
        k = min(5, len(raw) - 1)
        if k >= 2:
            lx = np.arange(k, dtype=np.float32); ly = np.log(np.maximum(raw[-k:], 0.001))
            mx, my = lx.mean(), ly.mean()
            slope = float(np.clip(np.sum((lx-mx)*(ly-my)) / (np.sum((lx-mx)**2) + 1e-8), -3.0, 0.0))
        else: slope = -0.3
        spread = float(np.std(raw[-min(10, len(raw)):])) if len(raw) > 1 else 0.01
        first_all = max(float(kv[0]), 0.001)
        rel_prog = float(min((first_all - last_val) / first_all, 1.0))
        metas.append([lid, min(n, SEQ_LEN)/SEQ_LEN, float(ANCHORS_f[kept[-1]])/10000.0,
                      last_val, (slope+3.0)/3.0, min(spread*50, 1.0), rel_prog])
        lvs.append(last_val)
    seqs_t = torch.from_numpy(np.stack(seqs).astype(np.float32)).to(DEVICE)
    meta_t = torch.from_numpy(np.array(metas, np.float32)).to(DEVICE)
    lid_t = meta_t[:,0].long()
    lv_t = torch.tensor(lvs, dtype=torch.float32, device=DEVICE)
    with torch.no_grad():
        locs = [m(seqs_t, lid_t, meta_t)[0] for m in models_019]
    return (lv_t + torch.stack(locs).mean(0)).clamp(0, 1)

# ── Calibrate blend on cal set ──
print("\nCalibrating on cal set...")
cal_targets = torch.tensor([t[4] for t in cal_tasks], device=DEVICE)
test_targets = torch.tensor([t[4] for t in test_tasks], device=DEVICE)

p016_cal = predict_016(cal_tasks)
p019_cal = predict_019(cal_tasks)
p016_test = predict_016(test_tasks)
p019_test = predict_019(test_tasks)

print("\nBlend sweep (cal set):")
best_cal = (999, 0.5, 0.011)
for w016 in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
    blend_cal = w016 * p016_cal + (1 - w016) * p019_cal
    for sigma in [0.010, 0.011, 0.012, 0.013]:
        pmfs = truncnorm_pmf_batch(blend_cal, torch.full_like(blend_cal, sigma))
        med, mean, _ = compute_nll(pmfs, cal_targets)
        if med < best_cal[0]:
            best_cal = (med, w016, sigma)
        if sigma == 0.011:
            print(f"  w016={w016:.1f}  σ={sigma:.3f}  cal NLL={med:.4f}")

w_best, s_best = best_cal[1], best_cal[2]
print(f"\nBest cal: w016={w_best}, σ={s_best}, NLL={best_cal[0]:.4f}")

# ── Evaluate on test set ──
blend_test = w_best * p016_test + (1 - w_best) * p019_test
pmfs_test = truncnorm_pmf_batch(blend_test, torch.full_like(blend_test, s_best))
med, mean, _ = compute_nll(pmfs_test, test_targets)
print(f"Test NLL: median={med:.4f}  mean={mean:.4f}")

# Also show individual models on test
for sigma in [s_best]:
    pmfs_016 = truncnorm_pmf_batch(p016_test, torch.full_like(p016_test, sigma))
    pmfs_019 = truncnorm_pmf_batch(p019_test, torch.full_like(p019_test, sigma))
    m016, _, _ = compute_nll(pmfs_016, test_targets)
    m019, _, _ = compute_nll(pmfs_019, test_targets)
    print(f"\nIndividual (σ={sigma}):")
    print(f"  EXP-016: {m016:.4f}")
    print(f"  EXP-019: {m019:.4f}")
    print(f"  Blend:   {med:.4f}")

# ── Generate eval submission ──
print("\nGenerating eval submission...")
eval_data, eval_learner = load_eval()

def eval_predict_016():
    seqs, metas, lvs = [], [], []
    for i, curve in enumerate(eval_data):
        obs_idx, obs_vals = get_observed(curve)
        lid = int(eval_learner[i]); vals = obs_vals.astype(np.float32); n = len(vals)
        raw = vals[-SEQ_LEN:] if n >= SEQ_LEN else np.concatenate([np.full(SEQ_LEN-n, vals[0], np.float32), vals])
        seqs.append(raw)
        metas.append([lid, min(n,50)/50.0, float(ANCHORS_f[obs_idx[-1]])/10000.0])
        lvs.append(float(raw[-1]))
    seqs_t = torch.from_numpy(np.stack(seqs)).to(DEVICE)
    meta_t = torch.from_numpy(np.array(metas, np.float32)).to(DEVICE)
    lid_t = meta_t[:,0].long()
    lv_t = torch.tensor(lvs, dtype=torch.float32, device=DEVICE)
    with torch.no_grad():
        delta = torch.stack([m(seqs_t, lid_t, meta_t) for m in models_016]).mean(0)
    return (lv_t + delta).clamp(0, 1)

def eval_predict_019():
    seqs, metas, lvs = [], [], []
    for i, curve in enumerate(eval_data):
        obs_idx, obs_vals = get_observed(curve)
        lid = int(eval_learner[i]); vals = obs_vals.astype(np.float32); n = len(vals)
        raw = vals[-SEQ_LEN:] if n >= SEQ_LEN else np.concatenate([np.full(SEQ_LEN-n, vals[0], np.float32), vals])
        diff_ch = np.concatenate([[0.0], np.diff(raw)]).astype(np.float32)
        first_v = max(float(raw[0]), 0.001)
        log_rel = np.log(np.maximum(raw, 0.001) / first_v).astype(np.float32)
        seqs.append(np.stack([raw, diff_ch, log_rel], axis=0))
        last_val = float(raw[-1])
        k = min(5, len(raw) - 1)
        if k >= 2:
            lx = np.arange(k, dtype=np.float32); ly = np.log(np.maximum(raw[-k:], 0.001))
            mx, my = lx.mean(), ly.mean()
            slope = float(np.clip(np.sum((lx-mx)*(ly-my)) / (np.sum((lx-mx)**2) + 1e-8), -3.0, 0.0))
        else: slope = -0.3
        spread = float(np.std(raw[-min(10, len(raw)):])) if len(raw) > 1 else 0.01
        first_all = max(float(vals[0]), 0.001)
        rel_prog = float(min((first_all - last_val) / first_all, 1.0))
        metas.append([lid, min(n, SEQ_LEN)/SEQ_LEN, float(ANCHORS_f[obs_idx[-1]])/10000.0,
                      last_val, (slope+3.0)/3.0, min(spread*50, 1.0), rel_prog])
        lvs.append(last_val)
    seqs_t = torch.from_numpy(np.stack(seqs).astype(np.float32)).to(DEVICE)
    meta_t = torch.from_numpy(np.array(metas, np.float32)).to(DEVICE)
    lid_t = meta_t[:,0].long()
    lv_t = torch.tensor(lvs, dtype=torch.float32, device=DEVICE)
    with torch.no_grad():
        locs = [m(seqs_t, lid_t, meta_t)[0] for m in models_019]
    return (lv_t + torch.stack(locs).mean(0)).clamp(0, 1)

ep016 = eval_predict_016()
ep019 = eval_predict_019()
blend_eval = w_best * ep016 + (1 - w_best) * ep019
pmfs_eval = truncnorm_pmf_batch(blend_eval, torch.full_like(blend_eval, s_best)).cpu().numpy()
make_submission(pmfs_eval, f"submissions/exp028_cnn_blend_w{int(w_best*10)}_{int(s_best*1000)}.csv")
print("Done!")
