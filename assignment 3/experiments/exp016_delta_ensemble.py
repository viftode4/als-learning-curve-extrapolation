"""EXP-016: Predict delta + ensemble.

Key insight: predict (y_target - last_val) instead of y_target.
  - Removes trivial "predict last_val" shortcut
  - CNN focuses on change/trend — the hard part
  - Typical deltas are small and nearly zero for converged curves
  - Sigma calibrated on delta+last_val = y_pred in original space

Also: ensemble 3 models to reduce variance (balanced time vs gain).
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
SEQ_LEN   = 50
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
    """Target = delta = y_true - last_val. Stores last_val separately."""
    seqs, lids, n_obs_a, last_anc_a, last_vals, targets_delta = [], [], [], [], [], []
    for ci in curve_indices:
        curve = data[ci]; valid = np.where(~np.isnan(curve))[0]
        if len(valid) < 17: continue
        lid = int(learner[ci]); vals = curve[valid].astype(np.float32)
        eps = range(max(10, len(valid)-50), len(valid)-16+1) if multi_truncate else [len(valid)-16]
        for ep in eps:
            kept = valid[:ep]; ti = kept[-1]+16
            if ti >= 137 or np.isnan(curve[ti]): continue
            n = ep; raw = vals[max(0,n-SEQ_LEN):n]
            if len(raw) < SEQ_LEN:
                raw = np.concatenate([np.full(SEQ_LEN-len(raw), raw[0], np.float32), raw])
            last_val = float(raw[-1])
            delta    = float(curve[ti]) - last_val          # ← TARGET is delta
            seqs.append(raw); lids.append(lid)
            n_obs_a.append(min(n,50)/50.0)
            last_anc_a.append(float(ANCHORS_f[kept[-1]])/10000.0)
            last_vals.append(last_val)
            targets_delta.append(delta)
    seqs_a = np.stack(seqs).astype(np.float32)
    meta   = np.column_stack([lids, n_obs_a, last_anc_a]).astype(np.float32)
    lv_a   = np.array(last_vals, dtype=np.float32)
    tgt_a  = np.array(targets_delta, dtype=np.float32)
    return seqs_a, meta, lv_a, tgt_a


print("Building datasets...")
tb = time.time()
tr_s, tr_m, tr_lv, tr_td = build_examples(train_idx, multi_truncate=True)
ca_s, ca_m, ca_lv, ca_td = build_examples(cal_idx,   multi_truncate=False)
te_s, te_m, te_lv, te_td = build_examples(test_idx,  multi_truncate=False)
print(f"  Train={len(tr_td)}, Cal={len(ca_td)}, Test={len(te_td)}  ({time.time()-tb:.1f}s)")

# True y_target = last_val + delta
ca_yt = ca_lv + ca_td   # shape (N,)
te_yt = te_lv + te_td

def to_gpu(*arrs): return [torch.from_numpy(a).to(DEVICE) for a in arrs]
tr_s_g, tr_m_g, tr_td_g = to_gpu(tr_s, tr_m, tr_td); tr_l_g = tr_m_g[:,0].long()
ca_s_g, ca_m_g, ca_td_g, ca_lv_g = to_gpu(ca_s, ca_m, ca_td, ca_lv); ca_l_g = ca_m_g[:,0].long()
te_s_g, te_m_g, te_td_g, te_lv_g = to_gpu(te_s, te_m, te_td, te_lv); te_l_g = te_m_g[:,0].long()
ca_yt_g = ca_lv_g + ca_td_g
te_yt_g = te_lv_g + te_td_g


# ── Model (same as exp011) ────────────────────────────────────────────────────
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
    dl  = DataLoader(TensorDataset(tr_s_g, tr_l_g, tr_m_g, tr_td_g),
                     batch_size=4096, shuffle=True, drop_last=False,
                     generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, epochs=60,
                                              steps_per_epoch=len(dl), pct_start=0.1)
    best_cal = 999; best_st = None; no_imp = 0

    for epoch in range(60):
        mdl.train()
        for sb, lb, mb, td_b in dl:
            delta_pred = mdl(sb, lb, mb)
            loss = nn.functional.huber_loss(delta_pred, td_b, delta=0.03)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step(); sch.step()

        mdl.eval()
        with torch.no_grad():
            cd = mdl(ca_s_g, ca_l_g, ca_m_g)   # predicted delta
            cy = ca_lv_g + cd                    # predicted y_target
            cm = torch.abs(cy - ca_yt_g).mean().item()
        if cm < best_cal:
            best_cal = cm; best_st = {k: v.clone() for k, v in mdl.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
        if no_imp >= 12:
            break

    mdl.load_state_dict(best_st)
    return mdl, best_cal


# ── Train 3-model ensemble ───────────────────────────────────────────────────
N_ENS = 3
print(f"\n--- Training {N_ENS} models ---")
models = []
for i in range(N_ENS):
    print(f"\nModel {i+1}/{N_ENS} (seed={i*7})...")
    mdl, best_cal = train_model(seed=i*7)
    mdl.eval()
    models.append(mdl)
    with torch.no_grad():
        td_p = mdl(te_s_g, te_l_g, te_m_g)
        ty_p = te_lv_g + td_p
        mae  = torch.abs(ty_p - te_yt_g).mean().item()
    print(f"  best_cal_MAE={best_cal:.4f}  test_MAE={mae:.4f}")


# ── Ensemble evaluation ──────────────────────────────────────────────────────
print("\n--- Ensemble evaluation ---")
with torch.no_grad():
    ca_delta_preds = torch.stack([m(ca_s_g, ca_l_g, ca_m_g) for m in models]).mean(0)
    te_delta_preds = torch.stack([m(te_s_g, te_l_g, te_m_g) for m in models]).mean(0)

ca_y_ens = ca_lv_g + ca_delta_preds
te_y_ens = te_lv_g + te_delta_preds
print(f"Cal MAE (ens):  {torch.abs(ca_y_ens - ca_yt_g).mean():.4f}")
print(f"Test MAE (ens): {torch.abs(te_y_ens - te_yt_g).mean():.4f}")

# Sigma calibration
print("\n--- Sigma calibration ---")
best_sigma = 0.013; best_nll = 999
for s in [x/1000 for x in range(5, 40)]:
    pmfs = truncnorm_pmf_batch(ca_y_ens, torch.full_like(ca_y_ens, s))
    nll, _, _ = compute_nll(pmfs, ca_yt_g)
    if nll < best_nll: best_nll = nll; best_sigma = s
print(f"  Best sigma={best_sigma:.3f}  cal_NLL={best_nll:.3f}")

pmfs = truncnorm_pmf_batch(te_y_ens, torch.full_like(te_y_ens, best_sigma))
te_nll, te_mean, _ = compute_nll(pmfs, te_yt_g)
print(f"  Test NLL={te_nll:.3f} (mean={te_mean:.3f})  gap={te_nll-best_nll:+.3f}")

# Single-model comparison
with torch.no_grad():
    te_y0 = te_lv_g + models[0](te_s_g, te_l_g, te_m_g)
best_s0 = 0.013; best_n0 = 999
for s in [x/1000 for x in range(5, 40)]:
    pmfs = truncnorm_pmf_batch(te_y0, torch.full_like(te_y0, s))
    nll, _, _ = compute_nll(pmfs, te_yt_g);
    if nll < best_n0: best_n0 = nll; best_s0 = s

print(f"\nSingle model NLL: {best_n0:.3f} (sigma={best_s0:.3f})")
print(f"Ensemble NLL:     {te_nll:.3f} (sigma={best_sigma:.3f})")
print(f"Exp011 baseline:  4.005")

torch.save({
    "states": [m.state_dict() for m in models],
    "sigma": best_sigma, "seq_len": SEQ_LEN,
}, "experiments/exp016_ensemble.pt")
print(f"\nDone in {time.time()-t0:.1f}s")
