"""EXP-029: Fix transformer generalization with MC-Dropout + Temperature scaling.

Uses existing EXP-022 model (no retraining needed).
1) MC-Dropout: keep dropout ON at test time, average 20 forward passes
2) Temperature scaling: divide logits by T, tune T on cal set
3) Combine both
"""
import sys, time
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.data import load_train, load_eval, get_observed, ANCHORS, N_BINS
from src.fast_knn import compute_nll, DEVICE
from src.submit import make_submission

ANCHORS_f  = ANCHORS.astype(np.float32)
LOG_ANCH   = np.log1p(ANCHORS).astype(np.float32)
LOG_ANCH_N = LOG_ANCH / LOG_ANCH[-1]
MAX_CTX    = 50

# ── Model definition (same as EXP-022) ──
class LCTransformer(nn.Module):
    def __init__(self, n_learners=12, d_model=128, n_head=4,
                 n_layers=4, dim_ff=256, n_bins=N_BINS, dropout=0.1):
        super().__init__()
        self.xy_enc = nn.Linear(2, d_model)
        self.lid_emb = nn.Embedding(n_learners, d_model)
        self.xt_enc = nn.Linear(1, d_model)
        self.query_sentinel = nn.Parameter(torch.zeros(d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_head, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(enc_layer, n_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, n_bins))
    def forward(self, lid, ctx_x, ctx_y, pad_mask, tgt_x):
        N, L = ctx_x.shape
        xy = torch.stack([ctx_x, ctx_y], dim=-1)
        ctx_tok = self.xy_enc(xy) + self.lid_emb(lid).unsqueeze(1)
        lid_feat = self.lid_emb(lid)
        tgt_tok = (self.xt_enc(tgt_x.unsqueeze(-1)) + self.query_sentinel + lid_feat).unsqueeze(1)
        tokens = torch.cat([ctx_tok, tgt_tok], dim=1)
        q_mask = torch.zeros(N, 1, dtype=torch.bool, device=lid.device)
        out = self.transformer(tokens, src_key_padding_mask=torch.cat([pad_mask, q_mask], dim=1))
        return self.head(out[:, -1])

# ── Load model ──
print("Loading EXP-022 transformer...")
ckpt = torch.load("experiments/exp022_model.pt", map_location=DEVICE, weights_only=False)
model = LCTransformer().to(DEVICE)
model.load_state_dict(ckpt["state"])
print(f"  Loaded ({ckpt['n_params']:,} params)")

# ── Data split ──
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
cal_targets = torch.tensor([t[4] for t in cal_tasks], device=DEVICE)
test_targets = torch.tensor([t[4] for t in test_tasks], device=DEVICE)
print(f"Cal: {len(cal_tasks)}, Test: {len(test_tasks)}")

def prepare_batched(tasks, batch_size=512):
    """Pre-pad tasks into batches for fast inference."""
    batches = []
    for start in range(0, len(tasks), batch_size):
        chunk = tasks[start:start+batch_size]
        N = len(chunk)
        lengths = [min(len(t[1]), MAX_CTX) for t in chunk]
        max_len = max(lengths)
        ctx_x_pad = torch.zeros(N, max_len)
        ctx_y_pad = torch.zeros(N, max_len)
        pad_mask  = torch.ones(N, max_len, dtype=torch.bool)
        tgt_xs = torch.zeros(N)
        lids   = torch.zeros(N, dtype=torch.long)
        for i, (ci, kept, kv, ti, tgt, lid) in enumerate(chunk):
            ctx_n = lengths[i]
            ctx_idx = kept[-ctx_n:]
            ctx_x_pad[i, :ctx_n] = torch.from_numpy(LOG_ANCH_N[ctx_idx])
            ctx_y_pad[i, :ctx_n] = torch.from_numpy(kv[-ctx_n:])
            pad_mask[i, :ctx_n] = False
            tgt_xs[i] = float(LOG_ANCH_N[ti])
            lids[i] = lid
        batches.append((lids.to(DEVICE), ctx_x_pad.to(DEVICE), ctx_y_pad.to(DEVICE),
                        pad_mask.to(DEVICE), tgt_xs.to(DEVICE)))
    return batches

def predict_logits(tasks, mc_dropout=False, n_samples=1):
    """Get raw logits for all tasks. Batched for speed."""
    if mc_dropout:
        model.train()
    else:
        model.eval()

    batches = prepare_batched(tasks)
    all_logits = None
    for s in range(n_samples):
        logits_list = []
        with torch.no_grad():
            for lid, ctx_x, ctx_y, pmask, tgt_x in batches:
                logits = model(lid, ctx_x, ctx_y, pmask, tgt_x)
                logits_list.append(logits)
        batch_logits = torch.cat(logits_list, dim=0)
        if all_logits is None:
            all_logits = batch_logits
        else:
            all_logits = all_logits + batch_logits

    model.eval()
    return all_logits / n_samples

# ═══════════════════════════════════════════════════
# 1) Baseline: standard inference
# ═══════════════════════════════════════════════════
print("\n" + "="*60)
print("1) Baseline (standard eval mode)")
print("="*60)
logits_cal = predict_logits(cal_tasks)
logits_test = predict_logits(test_tasks)

pmfs = torch.softmax(logits_cal, dim=-1)
med, mean, _ = compute_nll(pmfs, cal_targets)
print(f"  Cal  NLL: median={med:.4f}  mean={mean:.4f}")
pmfs = torch.softmax(logits_test, dim=-1)
med, mean, _ = compute_nll(pmfs, test_targets)
print(f"  Test NLL: median={med:.4f}  mean={mean:.4f}")

# ═══════════════════════════════════════════════════
# 2) Temperature scaling (tune on cal set)
# ═══════════════════════════════════════════════════
print("\n" + "="*60)
print("2) Temperature scaling")
print("="*60)
best_temp = (999, 1.0)
for T in [0.5, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.5, 2.0, 3.0, 5.0]:
    pmfs = torch.softmax(logits_cal / T, dim=-1)
    med, mean, _ = compute_nll(pmfs, cal_targets)
    marker = ""
    if med < best_temp[0]:
        best_temp = (med, T)
        marker = " *"
    print(f"  T={T:.1f}  cal NLL: median={med:.4f}  mean={mean:.4f}{marker}")

T_best = best_temp[1]
pmfs_test_temp = torch.softmax(logits_test / T_best, dim=-1)
med, mean, _ = compute_nll(pmfs_test_temp, test_targets)
print(f"\n  Best T={T_best} → test NLL: median={med:.4f}  mean={mean:.4f}")

# ═══════════════════════════════════════════════════
# 3) MC-Dropout (20 samples)
# ═══════════════════════════════════════════════════
print("\n" + "="*60)
print("3) MC-Dropout (20 forward passes)")
print("="*60)
N_MC = 5
mc_logits_cal = predict_logits(cal_tasks, mc_dropout=True, n_samples=N_MC)
mc_logits_test = predict_logits(test_tasks, mc_dropout=True, n_samples=N_MC)

pmfs = torch.softmax(mc_logits_cal, dim=-1)
med, mean, _ = compute_nll(pmfs, cal_targets)
print(f"  Cal  NLL: median={med:.4f}  mean={mean:.4f}")
pmfs = torch.softmax(mc_logits_test, dim=-1)
med_mc, mean_mc, _ = compute_nll(pmfs, test_targets)
print(f"  Test NLL: median={med_mc:.4f}  mean={mean_mc:.4f}")

# ═══════════════════════════════════════════════════
# 4) MC-Dropout + Temperature scaling
# ═══════════════════════════════════════════════════
print("\n" + "="*60)
print("4) MC-Dropout + Temperature scaling")
print("="*60)
best_combo = (999, 1.0)
for T in [0.5, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.5, 2.0, 3.0, 5.0]:
    pmfs = torch.softmax(mc_logits_cal / T, dim=-1)
    med, mean, _ = compute_nll(pmfs, cal_targets)
    marker = ""
    if med < best_combo[0]:
        best_combo = (med, T)
        marker = " *"
    print(f"  T={T:.1f}  cal NLL: median={med:.4f}  mean={mean:.4f}{marker}")

T_mc = best_combo[1]
pmfs_mc_temp = torch.softmax(mc_logits_test / T_mc, dim=-1)
med, mean, _ = compute_nll(pmfs_mc_temp, test_targets)
print(f"\n  Best T={T_mc} → test NLL: median={med:.4f}  mean={mean:.4f}")

# ═══════════════════════════════════════════════════
# 5) Best method + CNN blend
# ═══════════════════════════════════════════════════
print("\n" + "="*60)
print("5) Best transformer + EXP-016 CNN blend")
print("="*60)

# Load CNN predictions
class ResBlock(nn.Module):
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
        self.body = nn.Sequential(ResBlock(ch), ResBlock(ch), ResBlock(ch), ResBlock(ch))
        self.pool = nn.AdaptiveAvgPool1d(8)
        self.head = nn.Sequential(
            nn.Linear(ch*8 + emb_dim + 2, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.05),
            nn.Linear(128, 1))
    def forward(self, seq, lid, meta):
        x = self.stem(seq.unsqueeze(1)); x = self.body(x); x = self.pool(x).flatten(1)
        return self.head(torch.cat([x, self.emb(lid), meta[:,1:]], 1)).squeeze(1)

from src.fast_knn import truncnorm_pmf_batch
SEQ_LEN = 50
ckpt016 = torch.load("experiments/exp016_ensemble.pt", map_location=DEVICE, weights_only=False)
models_016 = []
for state in ckpt016["states"]:
    m = CurveNet016().to(DEVICE); m.load_state_dict(state); m.eval()
    models_016.append(m)

def get_cnn_pmfs(tasks):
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
    preds = (lv_t + delta).clamp(0, 1)
    return truncnorm_pmf_batch(preds, torch.full_like(preds, 0.011))

cnn_pmfs_cal = get_cnn_pmfs(cal_tasks)
cnn_pmfs_test = get_cnn_pmfs(test_tasks)

# Use best transformer PMFs (MC+Temp or just Temp)
best_tfm_logits_cal = mc_logits_cal if best_combo[0] < best_temp[0] else logits_cal
best_tfm_logits_test = mc_logits_test if best_combo[0] < best_temp[0] else logits_test
T_use = T_mc if best_combo[0] < best_temp[0] else T_best
method_name = "MC+Temp" if best_combo[0] < best_temp[0] else "Temp"

tfm_pmfs_cal = torch.softmax(best_tfm_logits_cal / T_use, dim=-1)
tfm_pmfs_test = torch.softmax(best_tfm_logits_test / T_use, dim=-1)

# Sweep blend weights
best_blend = (999, 0.0)
for alpha_tfm in [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]:
    log_ens = alpha_tfm * torch.log(tfm_pmfs_cal + 1e-10) + (1 - alpha_tfm) * torch.log(cnn_pmfs_cal + 1e-10)
    ens_pmf = torch.softmax(log_ens, dim=-1)
    med, mean, _ = compute_nll(ens_pmf, cal_targets)
    marker = ""
    if med < best_blend[0]:
        best_blend = (med, alpha_tfm)
        marker = " *"
    print(f"  α_tfm={alpha_tfm:.2f}  cal NLL: median={med:.4f}  mean={mean:.4f}{marker}")

alpha_best = best_blend[1]
log_ens_test = alpha_best * torch.log(tfm_pmfs_test + 1e-10) + (1 - alpha_best) * torch.log(cnn_pmfs_test + 1e-10)
ens_pmf_test = torch.softmax(log_ens_test, dim=-1)
med, mean, _ = compute_nll(ens_pmf_test, test_targets)
print(f"\n  Best α_tfm={alpha_best} ({method_name} T={T_use}) → test NLL: median={med:.4f}  mean={mean:.4f}")

# ═══════════════════════════════════════════════════
# Generate submissions for best methods
# ═══════════════════════════════════════════════════
print("\n" + "="*60)
print("Generating eval submissions")
print("="*60)

eval_data, eval_learner = load_eval()

def get_tfm_logits_eval(mc_dropout=False, n_samples=1):
    # Build eval tasks as pseudo-tasks for batched inference
    eval_tasks = []
    for i in range(len(eval_data)):
        curve = eval_data[i]
        obs_idx, obs_vals = get_observed(curve)
        lid = int(eval_learner[i])
        if len(obs_idx) < 1:
            eval_tasks.append((i, np.array([0]), np.array([0.5], dtype=np.float32),
                              0, 0.0, lid))
            continue
        tgt_idx = min(obs_idx[-1] + 16, len(ANCHORS) - 1)
        eval_tasks.append((i, obs_idx, obs_vals.astype(np.float32), tgt_idx, 0.0, lid))
    return predict_logits(eval_tasks, mc_dropout=mc_dropout, n_samples=n_samples)

def get_cnn_pmfs_eval():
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
    preds = (lv_t + delta).clamp(0, 1)
    return truncnorm_pmf_batch(preds, torch.full_like(preds, 0.011))

# Generate eval logits with best method
use_mc = best_combo[0] < best_temp[0]
if use_mc:
    print(f"Using MC-Dropout ({N_MC} samples) + T={T_mc}")
    eval_logits = get_tfm_logits_eval(mc_dropout=True, n_samples=N_MC)
    T_final = T_mc
else:
    print(f"Using Temperature scaling T={T_best}")
    eval_logits = get_tfm_logits_eval(mc_dropout=False, n_samples=1)
    T_final = T_best

# Submission 1: Transformer with best regularization
tfm_pmfs_eval = torch.softmax(eval_logits / T_final, dim=-1).cpu().numpy()
make_submission(tfm_pmfs_eval, f"submissions/exp029_tfm_{'mc' if use_mc else 'temp'}_T{T_final:.1f}.csv")

# Submission 2: Best blend with CNN
if alpha_best > 0:
    cnn_pmfs_eval = get_cnn_pmfs_eval()
    tfm_pmfs_eval_t = torch.from_numpy(tfm_pmfs_eval).to(DEVICE)
    log_ens = alpha_best * torch.log(tfm_pmfs_eval_t + 1e-10) + (1 - alpha_best) * torch.log(cnn_pmfs_eval + 1e-10)
    ens_pmf_eval = torch.softmax(log_ens, dim=-1).cpu().numpy()
    make_submission(ens_pmf_eval, f"submissions/exp029_blend_a{int(alpha_best*100):02d}_T{T_final:.1f}.csv")

print("\nDone!")
