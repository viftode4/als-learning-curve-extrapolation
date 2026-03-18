"""EXP-018: Delta ensemble with longer sequence (SEQ_LEN=100).

Key idea: see twice as much curve history → better long-term trend extrapolation.
Curves can have up to 137 anchors, so SEQ_LEN=100 captures most of the history.
Same delta prediction + 3-model ensemble approach as exp016.
"""
import sys, time, math
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from src.data import load_train, load_eval, get_observed, ANCHORS
from src.fast_knn import truncnorm_pmf_batch, compute_nll, DEVICE
from src.submit import make_submission

t0 = time.time()
SEQ_LEN   = 100   # ← doubled from exp016's 50
ANCHORS_f = ANCHORS.astype(np.float32)
data, learner = load_train()

rng = np.random.default_rng(42)
train_idx, cal_idx, test_idx = [], [], []
for lid in range(12):
    mask = np.where(learner == lid)[0]
    perm = rng.permutation(mask)
    n = len(perm); nt = int(n * 0.15)
    test_idx.extend(perm[:nt]); cal_idx.extend(perm[nt:2*nt]); train_idx.extend(perm[2*nt:])
train_idx, cal_idx, test_idx = map(np.array, [train_idx, cal_idx, test_idx])
print(f"Split: train={len(train_idx)} cal={len(cal_idx)} test={len(test_idx)}")


def build_examples(curve_indices, multi_truncate=True):
    seqs, lids, n_obs_a, last_anc_a, last_vals, targets_delta = [], [], [], [], [], []
    for ci in curve_indices:
        curve = data[ci]; valid = np.where(~np.isnan(curve))[0]
        if len(valid) < 17: continue
        lid = int(learner[ci]); vals = curve[valid].astype(np.float32)
        eps = range(max(10, len(valid)-SEQ_LEN), len(valid)-16+1) if multi_truncate else [len(valid)-16]
        for ep in eps:
            kept = valid[:ep]; ti = kept[-1]+16
            if ti >= 137 or np.isnan(curve[ti]): continue
            n = ep; raw = vals[max(0,n-SEQ_LEN):n]
            if len(raw) < SEQ_LEN:
                raw = np.concatenate([np.full(SEQ_LEN-len(raw), raw[0], np.float32), raw])
            last_val = float(raw[-1])
            delta    = float(curve[ti]) - last_val
            seqs.append(raw); lids.append(lid)
            n_obs_a.append(min(n, SEQ_LEN) / SEQ_LEN)
            last_anc_a.append(float(ANCHORS_f[kept[-1]])/10000.0)
            last_vals.append(last_val); targets_delta.append(delta)
    seqs_a = np.stack(seqs).astype(np.float32)
    meta   = np.column_stack([lids, n_obs_a, last_anc_a]).astype(np.float32)
    return seqs_a, meta, np.array(last_vals, np.float32), np.array(targets_delta, np.float32)


print("Building datasets...")
tb = time.time()
tr_s, tr_m, tr_lv, tr_td = build_examples(train_idx, multi_truncate=True)
ca_s, ca_m, ca_lv, ca_td = build_examples(cal_idx,   multi_truncate=False)
te_s, te_m, te_lv, te_td = build_examples(test_idx,  multi_truncate=False)
print(f"  Train={len(tr_td)}, Cal={len(ca_td)}, Test={len(te_td)}  ({time.time()-tb:.1f}s)")

# Training data stays on CPU (too large for GPU), eval data goes to GPU
def to_gpu(*arrs): return [torch.from_numpy(a).to(DEVICE) for a in arrs]
tr_s_cpu = torch.from_numpy(tr_s); tr_m_cpu = torch.from_numpy(tr_m)
tr_td_cpu = torch.from_numpy(tr_td); tr_l_cpu = tr_m_cpu[:,0].long()

ca_s_g, ca_m_g, ca_td_g, ca_lv_g = to_gpu(ca_s, ca_m, ca_td, ca_lv); ca_l_g = ca_m_g[:,0].long()
te_s_g, te_m_g, te_td_g, te_lv_g = to_gpu(te_s, te_m, te_td, te_lv); te_l_g = te_m_g[:,0].long()
ca_yt_g = ca_lv_g + ca_td_g; te_yt_g = te_lv_g + te_td_g


class ResBlock(nn.Module):
    def __init__(self, ch, k=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch),
        )
    def forward(self, x): return torch.relu(self.net(x) + x)

class CurveNet(nn.Module):
    def __init__(self, n_learners=12, emb_dim=16, ch=64):
        super().__init__()
        self.emb  = nn.Embedding(n_learners, emb_dim)
        self.stem = nn.Sequential(nn.Conv1d(1, ch, 5, padding=2), nn.BatchNorm1d(ch), nn.ReLU())
        self.body = nn.Sequential(ResBlock(ch), ResBlock(ch), ResBlock(ch), ResBlock(ch))
        self.pool = nn.AdaptiveAvgPool1d(8)
        head_in = ch*8 + emb_dim + 2
        self.head = nn.Sequential(
            nn.Linear(head_in, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.05),
            nn.Linear(128, 1),
        )
    def forward(self, seq, lid, meta):
        x = self.stem(seq.unsqueeze(1)); x = self.body(x); x = self.pool(x).flatten(1)
        return self.head(torch.cat([x, self.emb(lid), meta[:,1:]], 1)).squeeze(1)


def train_model(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    mdl = CurveNet().to(DEVICE)
    dl  = DataLoader(TensorDataset(tr_s_cpu, tr_l_cpu, tr_m_cpu, tr_td_cpu),
                     batch_size=2048, shuffle=True, drop_last=False,
                     pin_memory=True, num_workers=0,
                     generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, epochs=60,
                                              steps_per_epoch=len(dl), pct_start=0.1)
    best_cal = 999; best_st = None; no_imp = 0

    for epoch in range(60):
        mdl.train()
        for sb, lb, mb, td_b in dl:
            sb, lb, mb, td_b = sb.to(DEVICE), lb.to(DEVICE), mb.to(DEVICE), td_b.to(DEVICE)
            pred = mdl(sb, lb, mb)
            loss = nn.functional.huber_loss(pred, td_b, delta=0.03)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step(); sch.step()

        mdl.eval()
        with torch.no_grad():
            cd = mdl(ca_s_g, ca_l_g, ca_m_g)
            cy = ca_lv_g + cd
            cm = torch.abs(cy - ca_yt_g).mean().item()
        if cm < best_cal:
            best_cal = cm; best_st = {k: v.clone() for k, v in mdl.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
        if no_imp >= 12: break

    mdl.load_state_dict(best_st)
    return mdl, best_cal


N_ENS = 3
print(f"\n--- Training {N_ENS} models (SEQ_LEN={SEQ_LEN}) ---")
models = []
for i in range(N_ENS):
    print(f"\nModel {i+1}/{N_ENS} (seed={i*7})...")
    mdl, best_cal = train_model(seed=i*7)
    mdl.eval(); models.append(mdl)
    with torch.no_grad():
        td_p = mdl(te_s_g, te_l_g, te_m_g)
        mae  = torch.abs(te_lv_g + td_p - te_yt_g).mean().item()
    print(f"  cal_MAE={best_cal:.4f}  test_MAE={mae:.4f}")

print("\n--- Ensemble evaluation ---")
with torch.no_grad():
    ca_dp = torch.stack([m(ca_s_g, ca_l_g, ca_m_g) for m in models]).mean(0)
    te_dp = torch.stack([m(te_s_g, te_l_g, te_m_g) for m in models]).mean(0)
ca_yp = ca_lv_g + ca_dp; te_yp = te_lv_g + te_dp
print(f"Cal MAE: {torch.abs(ca_yp - ca_yt_g).mean():.4f}")
print(f"Test MAE: {torch.abs(te_yp - te_yt_g).mean():.4f}")

print("\n--- Sigma calibration ---")
best_sigma = 0.011; best_nll = 999
for s in [x/1000 for x in range(5, 40)]:
    pmfs = truncnorm_pmf_batch(ca_yp, torch.full_like(ca_yp, s))
    nll, _, _ = compute_nll(pmfs, ca_yt_g)
    if nll < best_nll: best_nll = nll; best_sigma = s
print(f"Best sigma={best_sigma:.3f}  cal_NLL={best_nll:.3f}")

pmfs = truncnorm_pmf_batch(te_yp, torch.full_like(te_yp, best_sigma))
te_nll, te_mean, _ = compute_nll(pmfs, te_yt_g)
print(f"Test NLL={te_nll:.3f} (mean={te_mean:.3f})  gap={te_nll-best_nll:+.3f}")
print(f"\nExp016 baseline: 3.814")

torch.save({
    "states": [m.state_dict() for m in models],
    "sigma": best_sigma, "seq_len": SEQ_LEN,
}, "experiments/exp018_model.pt")
print(f"\nDone in {time.time()-t0:.1f}s")
