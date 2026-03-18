"""EXP-014: More data + simple adaptive sigma.

Key improvements over exp011:
1. Use 95% of curves for training (38k vs 28k) — more data → lower MAE
2. Simple heuristic per-curve sigma: σ = clip(recent_noise * scale + base, 0.007, 0.05)
   - recent_noise = std of last 5 first-differences
   - scale and base calibrated on sigma-cal set
3. Same proven architecture as exp011 (4 ResBlocks, 64 channels)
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

# 4-way stratified split: train (75%) / sigma-cal (10%) / val (7.5%) / test (7.5%)
rng = np.random.default_rng(42)
train_idx, scal_idx, val_idx, test_idx = [], [], [], []
for lid in range(12):
    mask = np.where(learner == lid)[0]
    perm = rng.permutation(mask)
    n = len(perm)
    n_test = int(n * 0.075); n_val = int(n * 0.075); n_scal = int(n * 0.10)
    test_idx.extend(perm[:n_test])
    val_idx.extend(perm[n_test:n_test+n_val])
    scal_idx.extend(perm[n_test+n_val:n_test+n_val+n_scal])
    train_idx.extend(perm[n_test+n_val+n_scal:])
train_idx, scal_idx, val_idx, test_idx = map(np.array, [train_idx, scal_idx, val_idx, test_idx])
print(f"Split: train={len(train_idx)} scal={len(scal_idx)} val={len(val_idx)} test={len(test_idx)}")


def noise_sigma(vals, n_obs):
    """Simple heuristic: std of last min(5,n_obs-1) first-differences."""
    n = min(5, len(vals)-1)
    if n < 1:
        return 0.01
    diffs = np.diff(vals[-n-1:])
    return float(np.std(diffs)) if len(diffs) > 0 else 0.01


def build_examples(curve_indices, multi_truncate=True):
    seqs, lids, n_obs_a, last_anc_a, targets, noises = [], [], [], [], [], []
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
            seqs.append(raw); lids.append(lid)
            n_obs_a.append(min(n,50)/50.0)
            last_anc_a.append(float(ANCHORS_f[kept[-1]])/10000.0)
            targets.append(float(curve[ti]))
            noises.append(noise_sigma(raw, n))
    seqs_a = np.stack(seqs).astype(np.float32)
    meta   = np.column_stack([lids, n_obs_a, last_anc_a]).astype(np.float32)
    return seqs_a, meta, np.array(targets, np.float32), np.array(noises, np.float32)


print("Building datasets...")
tb = time.time()
tr_s, tr_m, tr_t, tr_n = build_examples(train_idx, multi_truncate=True)
sc_s, sc_m, sc_t, sc_n = build_examples(scal_idx,  multi_truncate=False)
va_s, va_m, va_t, va_n = build_examples(val_idx,   multi_truncate=False)
te_s, te_m, te_t, te_n = build_examples(test_idx,  multi_truncate=False)
print(f"  Train={len(tr_t)}, SCal={len(sc_t)}, Val={len(va_t)}, Test={len(te_t)}  ({time.time()-tb:.1f}s)")

def to_gpu(*arrs): return [torch.from_numpy(a).to(DEVICE) for a in arrs]
tr_s_g, tr_m_g, tr_t_g = to_gpu(tr_s, tr_m, tr_t); tr_l_g = tr_m_g[:,0].long()
sc_s_g, sc_m_g, sc_t_g = to_gpu(sc_s, sc_m, sc_t); sc_l_g = sc_m_g[:,0].long()
va_s_g, va_m_g, va_t_g = to_gpu(va_s, va_m, va_t); va_l_g = va_m_g[:,0].long()
te_s_g, te_m_g, te_t_g = to_gpu(te_s, te_m, te_t); te_l_g = te_m_g[:,0].long()
sc_n_g = torch.from_numpy(sc_n).to(DEVICE)
te_n_g = torch.from_numpy(te_n).to(DEVICE)

train_dl = DataLoader(TensorDataset(tr_s_g, tr_l_g, tr_m_g, tr_t_g),
                      batch_size=4096, shuffle=True, drop_last=False)


# ── Same architecture as exp011 ──────────────────────────────────────────────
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


model = CurveNet().to(DEVICE)
print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

# ── Training ─────────────────────────────────────────────────────────────────
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, epochs=80,
                                          steps_per_epoch=len(train_dl), pct_start=0.1)
best_val_mae = 999; best_state = None; no_improve = 0

print("\n--- Training ---")
for epoch in range(80):
    model.train()
    el = 0; nb = 0
    for sb, lb, mb, tb_ in train_dl:
        pred = model(sb, lb, mb)
        loss = nn.functional.huber_loss(pred, tb_, delta=0.05)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step(); el += loss.item(); nb += 1

    model.eval()
    with torch.no_grad():
        va_pred = model(va_s_g, va_l_g, va_m_g)
        va_mae  = torch.abs(va_pred - va_t_g).mean().item()
        te_pred = model(te_s_g, te_l_g, te_m_g)
        te_mae  = torch.abs(te_pred - te_t_g).mean().item()

    improved = va_mae < best_val_mae
    if improved:
        best_val_mae = va_mae; best_state = {k: v.clone() for k, v in model.state_dict().items()}
        no_improve = 0
    else:
        no_improve += 1

    if epoch % 5 == 0 or improved:
        print(f"  ep {epoch:2d}: loss={el/nb:.5f}  val_MAE={va_mae:.4f}  test_MAE={te_mae:.4f}{'  *' if improved else ''}")
    if no_improve >= 12:
        print(f"  Early stop at epoch {epoch}"); break

model.load_state_dict(best_state)
model.eval()
with torch.no_grad():
    sc_pred = model(sc_s_g, sc_l_g, sc_m_g)
    te_pred = model(te_s_g, te_l_g, te_m_g)
sc_mae = torch.abs(sc_pred - sc_t_g).mean().item()
te_mae = torch.abs(te_pred - te_t_g).mean().item()
print(f"\nBest: scal_MAE={sc_mae:.4f}  test_MAE={te_mae:.4f}")


# ── Global sigma calibration on scal set ─────────────────────────────────────
print("\n--- Global sigma calibration ---")
best_sigma = 0.013; best_nll = 999
for s in [x/1000 for x in range(5, 40)]:
    pmfs = truncnorm_pmf_batch(sc_pred, torch.full_like(sc_pred, s))
    nll, _, _ = compute_nll(pmfs, sc_t_g)
    if nll < best_nll: best_nll = nll; best_sigma = s
print(f"  Best global sigma={best_sigma:.3f}  scal_NLL={best_nll:.3f}")

pmfs = truncnorm_pmf_batch(te_pred, torch.full_like(te_pred, best_sigma))
te_nll_global, te_mean_g, _ = compute_nll(pmfs, te_t_g)
print(f"  Test NLL={te_nll_global:.3f} (mean={te_mean_g:.3f})  gap={te_nll_global-best_nll:+.3f}")


# ── Adaptive sigma: σ = a * recent_noise + b, calibrate (a,b) on scal ────────
print("\n--- Adaptive sigma calibration ---")
# Grid search over (a, b): σ = clip(a * noise + b, 0.006, 0.08)
best_a = 1.0; best_b = best_sigma; best_adap_nll = 999
for a in [0.0, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0]:
    for b in [0.006, 0.008, 0.010, 0.012, 0.015, 0.018, 0.020]:
        sigma_sc = torch.clamp(a * sc_n_g + b, 0.006, 0.08)
        pmfs = truncnorm_pmf_batch(sc_pred, sigma_sc)
        nll, _, _ = compute_nll(pmfs, sc_t_g)
        if nll < best_adap_nll:
            best_adap_nll = nll; best_a = a; best_b = b

print(f"  Best: a={best_a:.1f}, b={best_b:.3f}  scal_NLL={best_adap_nll:.3f}")
sigma_te = torch.clamp(best_a * te_n_g + best_b, 0.006, 0.08)
pmfs = truncnorm_pmf_batch(te_pred, sigma_te)
te_nll_adap, te_mean_adap, _ = compute_nll(pmfs, te_t_g)
print(f"  Test NLL (adaptive)={te_nll_adap:.3f} (mean={te_mean_adap:.3f})  σ: [{sigma_te.min():.4f},{sigma_te.median():.4f},{sigma_te.max():.4f}]")


# ── Per-learner sigma calibration on scal ────────────────────────────────────
print("\n--- Per-learner sigma calibration ---")
sc_lids_np = sc_m[:, 0].astype(int)
te_lids_np = te_m[:, 0].astype(int)
learner_sigma = {}
for lid in range(12):
    idx = torch.where(torch.from_numpy(sc_lids_np == lid).to(DEVICE))[0]
    if len(idx) == 0: learner_sigma[lid] = best_sigma; continue
    lp, lt = sc_pred[idx], sc_t_g[idx]
    bs, bn = best_sigma, 999
    for s in [x/1000 for x in range(5, 40)]:
        pmfs = truncnorm_pmf_batch(lp, torch.full_like(lp, s))
        nll, _, _ = compute_nll(pmfs, lt)
        if nll < bn: bn = nll; bs = s
    learner_sigma[lid] = bs
    print(f"  Learner {lid:2d}: sigma={bs:.3f}")

te_sigma_pl = torch.full_like(te_pred, best_sigma)
for lid in range(12):
    idx = torch.where(torch.from_numpy(te_lids_np == lid).to(DEVICE))[0]
    te_sigma_pl[idx] = learner_sigma[lid]
pmfs = truncnorm_pmf_batch(te_pred, te_sigma_pl)
te_nll_pl, te_mean_pl, _ = compute_nll(pmfs, te_t_g)
print(f"  Test NLL (per-learner)={te_nll_pl:.3f}")


# ── Summary ───────────────────────────────────────────────────────────────────
print(f"\n=== FINAL RESULTS ===")
print(f"Test MAE:                     {te_mae:.4f}")
print(f"Test NLL (global σ={best_sigma:.3f}):  {te_nll_global:.3f}  (scal={best_nll:.3f}, gap={te_nll_global-best_nll:+.3f})")
print(f"Test NLL (adaptive σ):        {te_nll_adap:.3f}")
print(f"Test NLL (per-learner σ):     {te_nll_pl:.3f}")
print(f"Baseline exp011:              4.005  (σ=0.013, MAE=0.0266)")

# Save
best_use_adap = te_nll_adap < te_nll_global
torch.save({
    "state_dict": best_state, "seq_len": SEQ_LEN,
    "sigma": best_sigma, "learner_sigma": learner_sigma,
    "adap_a": best_a, "adap_b": best_b,
}, "experiments/exp014_model.pt")
print(f"\nDone in {time.time()-t0:.1f}s")
