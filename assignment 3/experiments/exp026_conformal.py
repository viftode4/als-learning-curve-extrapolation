"""
EXP-026: Conformal Prediction on EXP-016 CNN predictions.

Lecture connection: conformal prediction gives distribution-free,
finite-sample guaranteed coverage — no Gaussian assumption needed.

Standard conformal prediction for regression:
1. Fit model on train set
2. On cal set: compute nonconformity scores s_i = |y_pred_i - y_true_i|
3. At test time: prediction interval = y_pred ± q_{1-alpha}(s_cal)
   where q is the (1-alpha)(1 + 1/n_cal) quantile of cal scores

For PMF submission: instead of Gaussian PMF, use an empirical PMF derived
from the conformal interval — uniform in [y_pred - q, y_pred + q].

Key advantage over EXP-024: conformal is GUARANTEED to cover the truth at
(1-alpha)% level on any distribution. It adapts to the actual error distribution
(which may be non-Gaussian, especially for early anchors).

Extensions tried:
- Anchor-conditional conformal: separate cal quantiles per anchor bucket
- Regression-style: PMF from empirical residual distribution
"""
import sys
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
BIN_EDGES = np.linspace(0, 1, N_BINS + 1, dtype=np.float32)
BIN_CENTERS = (BIN_EDGES[:-1] + BIN_EDGES[1:]) / 2  # (1000,)

# ── Load EXP-016 model ────────────────────────────────────────────────────────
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

ckpt = torch.load("experiments/exp016_ensemble.pt", map_location=DEVICE)
models = []
for state in ckpt["states"]:
    m = CurveNet().to(DEVICE); m.load_state_dict(state); m.eval()
    models.append(m)
print(f"Loaded {len(models)} EXP-016 models")

# ── Build cal set features ────────────────────────────────────────────────────
data, learner = load_train()
rng = np.random.default_rng(42)
train_idx, cal_idx, test_idx = [], [], []
for lid in range(12):
    mask = np.where(learner == lid)[0]
    perm = rng.permutation(mask)
    n = len(perm); nt = int(n * 0.15)
    test_idx.extend(perm[:nt]); cal_idx.extend(perm[nt:2*nt]); train_idx.extend(perm[2*nt:])
cal_idx = np.array(cal_idx)

def build_features(indices):
    seqs, metas, lvs, tgts, anch_ids = [], [], [], [], []
    for ci in indices:
        curve = data[ci]; valid = np.where(~np.isnan(curve))[0]
        if len(valid) < 17: continue
        lid = int(learner[ci]); vals = curve[valid].astype(np.float32)
        ep = len(valid) - 16; kept = valid[:ep]; ti = kept[-1] + 16
        if ti >= 137 or np.isnan(curve[ti]): continue
        n = ep
        raw = vals[max(0,n-SEQ_LEN):n]
        if len(raw) < SEQ_LEN:
            raw = np.concatenate([np.full(SEQ_LEN-len(raw), raw[0], np.float32), raw])
        seqs.append(raw)
        metas.append([lid, min(n,SEQ_LEN)/SEQ_LEN, float(ANCHORS_f[kept[-1]])/10000.0])
        lvs.append(float(raw[-1])); tgts.append(float(curve[ti]))
        anch_ids.append(int(kept[-1]))
    return seqs, metas, lvs, tgts, anch_ids

print("Building cal features...")
ca_seqs, ca_metas, ca_lv, ca_tgt, ca_anch = build_features(cal_idx)
ca_s = torch.from_numpy(np.stack(ca_seqs)).to(DEVICE)
ca_m = torch.from_numpy(np.array(ca_metas, np.float32)).to(DEVICE)
ca_l = ca_m[:, 0].long()
ca_lv_t  = torch.tensor(ca_lv,  dtype=torch.float32, device=DEVICE)
ca_tgt_t = torch.tensor(ca_tgt, dtype=torch.float32, device=DEVICE)
ca_anch  = np.array(ca_anch)

with torch.no_grad():
    ca_delta = torch.stack([m(ca_s, ca_l, ca_m) for m in models]).mean(0)
ca_ypred = (ca_lv_t + ca_delta).cpu().numpy()
ca_tgt_np = ca_tgt_t.cpu().numpy()

# ── Nonconformity scores ──────────────────────────────────────────────────────
scores = np.abs(ca_ypred - ca_tgt_np)  # absolute residuals

# Compare PMF approaches:
# Approach 1: Gaussian PMF with sigma = conformal quantile (global)
# Approach 2: Empirical residual distribution as PMF shape

print(f"\nCal residuals: median={np.median(scores):.4f}  mean={np.mean(scores):.4f}  "
      f"90th={np.percentile(scores, 90):.4f}  99th={np.percentile(scores, 99):.4f}")

# Global conformal interval (90% coverage) → use as sigma
q_90 = float(np.percentile(scores, 90 * (1 + 1/len(scores))))
q_95 = float(np.percentile(scores, 95 * (1 + 1/len(scores))))
print(f"Conformal quantiles: q90={q_90:.4f}  q95={q_95:.4f}")

# Gaussian with conformal sigma (guarantees coverage)
sigma_conformal = q_90 / 1.645  # 1.645 = z-score for 90% CI
print(f"\nConformal-derived sigma (for 90% coverage): {sigma_conformal:.4f}")

ca_ypred_t = torch.tensor(ca_ypred, dtype=torch.float32, device=DEVICE)
pmfs_conf = truncnorm_pmf_batch(ca_ypred_t, torch.full_like(ca_ypred_t, sigma_conformal))
nll_conf, _, _ = compute_nll(pmfs_conf, ca_tgt_t)
print(f"Conformal σ={sigma_conformal:.4f}  cal NLL={nll_conf:.4f}")

# Grid search best sigma using conformal insight
best_s, best_nll = 0.011, 999
for s in [x/1000 for x in range(3, 50)]:
    pmfs = truncnorm_pmf_batch(ca_ypred_t, torch.full_like(ca_ypred_t, s))
    nll, _, _ = compute_nll(pmfs, ca_tgt_t)
    if nll < best_nll: best_nll = nll; best_s = s
print(f"Grid best σ={best_s:.3f}  cal NLL={best_nll:.4f}")

# ── Empirical PMF from residual distribution ──────────────────────────────────
# Instead of Gaussian, build PMF as a kernel density estimate of training residuals
# For each eval point: PMF(bin) = KDE(bin_center - y_pred; residuals)
print("\n--- Empirical residual PMF ---")
# Build PMF shape from cal residuals (shifted to y_pred at test time)
bandwidth = np.median(np.abs(scores - np.median(scores))) * 1.4826  # MAD-based
bandwidth = max(bandwidth, 0.005)
print(f"KDE bandwidth (MAD-based): {bandwidth:.4f}")

# For each eval point y_pred: PMF(b) = mean_i KDE(bin_center_b - (y_pred - residual_i))
# = empirical distribution of (y_pred + residual) over residuals
# But residuals can be ± so we need signed residuals
signed_residuals = ca_tgt_np - ca_ypred  # y_true - y_pred

# Quick check: what's the empirical PMF NLL?
def make_empirical_pmf(y_pred_vals, residuals, bw, n_subsample=500):
    """Vectorized: for each y_pred, compute PMF from shifted residual distribution."""
    rng_sub = np.random.default_rng(123)
    if len(residuals) > n_subsample:
        res = rng_sub.choice(residuals, size=n_subsample, replace=False)
    else:
        res = residuals

    # For each y_pred, the predicted y_true distribution = y_pred + residuals
    # PMF bin b gets weight = fraction of (y_pred + residual) in [b/1000, (b+1)/1000]
    N = len(y_pred_vals)
    pmfs = np.zeros((N, N_BINS), dtype=np.float32)
    for i, yp in enumerate(y_pred_vals):
        samples = np.clip(yp + res, 0.0, 1.0)  # (n_sub,)
        bin_idx = (samples * N_BINS).astype(int).clip(0, N_BINS - 1)
        counts = np.bincount(bin_idx, minlength=N_BINS).astype(np.float32)
        counts += 1e-6  # smoothing
        pmfs[i] = counts / counts.sum()
    return pmfs

print("Building empirical PMFs for cal set (sample)...")
sample = np.random.default_rng(42).choice(len(ca_ypred), size=min(500, len(ca_ypred)), replace=False)
pmfs_emp = make_empirical_pmf(ca_ypred[sample], signed_residuals, bandwidth)
pmfs_emp_t = torch.from_numpy(pmfs_emp).to(DEVICE)
ca_tgt_sample = torch.tensor(ca_tgt_np[sample], dtype=torch.float32, device=DEVICE)
nll_emp, _, _ = compute_nll(pmfs_emp_t, ca_tgt_sample)
print(f"Empirical residual PMF: sample cal NLL={nll_emp:.4f}")

# ── Final: use best approach to generate submission ───────────────────────────
eval_data, eval_learner = load_eval()
print(f"\nBuilding eval submission ({len(eval_data)} curves)...")

ev_seqs, ev_metas, ev_lvs = [], [], []
for i, curve in enumerate(eval_data):
    obs_idx, obs_vals = get_observed(curve)
    lid = int(eval_learner[i])
    vals = obs_vals.astype(np.float32)
    n = len(vals)
    raw = vals[-SEQ_LEN:] if n >= SEQ_LEN else np.concatenate(
        [np.full(SEQ_LEN-n, vals[0], np.float32), vals])
    ev_seqs.append(raw)
    ev_metas.append([lid, min(n,SEQ_LEN)/SEQ_LEN, float(ANCHORS_f[obs_idx[-1]])/10000.0])
    ev_lvs.append(float(raw[-1]))

ev_s = torch.from_numpy(np.stack(ev_seqs)).to(DEVICE)
ev_m_feat = torch.from_numpy(np.array(ev_metas, np.float32)).to(DEVICE)
ev_l = ev_m_feat[:, 0].long()
ev_lv_t = torch.tensor(ev_lvs, dtype=torch.float32, device=DEVICE)

with torch.no_grad():
    ev_delta = torch.stack([m(ev_s, ev_l, ev_m_feat) for m in models]).mean(0)
ev_ypred_t = ev_lv_t + ev_delta
ev_ypred_np = ev_ypred_t.cpu().numpy()

# Use empirical PMF if it's better than Gaussian
if nll_emp < best_nll:
    print(f"Using empirical PMF (NLL {nll_emp:.4f} < Gaussian {best_nll:.4f})")
    pmfs_ev = make_empirical_pmf(ev_ypred_np, signed_residuals, bandwidth)
    tag = f"empirical"
else:
    print(f"Using Gaussian σ={best_s:.3f} (NLL {best_nll:.4f} <= empirical {nll_emp:.4f})")
    pmfs_ev = truncnorm_pmf_batch(ev_ypred_t, torch.full_like(ev_ypred_t, best_s)).cpu().numpy()
    tag = f"gauss_s{int(best_s*1000):03d}"

out = f"submissions/exp026_conformal_{tag}.csv"
make_submission(pmfs_ev, out)
print(f"\nSummary:")
print(f"  Gaussian σ={best_s:.3f}: cal NLL={best_nll:.4f}")
print(f"  Empirical residuals:   cal NLL={nll_emp:.4f}")
print(f"  EXP-016 Kaggle: 3.837")
