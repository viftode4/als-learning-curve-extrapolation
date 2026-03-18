"""EXP-036: Conformal / Empirical Residual PMF.

Instead of assuming Gaussian(mu, sigma=0.011), use the EMPIRICAL distribution
of residuals from the cal set. This captures asymmetry, heavy tails, and
non-Gaussian behavior.

Approaches tested:
  A) Global residual KDE → PMF (shift template to each mu)
  B) Asymmetric Gaussian (fit separate sigma_left, sigma_right)
  C) Mu-dependent sigma (sigma varies with prediction value)
  D) Conformal quantile bands → PMF reconstruction
  E) Mixture of global KDE + Gaussian (best of both)
"""
import sys, time
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from src.data import load_train, load_eval, get_observed, ANCHORS, N_BINS
from src.fast_knn import truncnorm_pmf_batch, compute_nll, DEVICE
from src.submit import make_submission

t0 = time.time()
SEQ_LEN   = 50
ANCHORS_f = ANCHORS.astype(np.float32)

# ── EXP-016 architecture ──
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

# ── Load models ──
print("Loading EXP-016 models...")
ckpt = torch.load("experiments/exp016_ensemble.pt", map_location=DEVICE, weights_only=False)
models = []
for state in ckpt["states"]:
    m = CurveNet016().to(DEVICE); m.load_state_dict(state); m.eval()
    models.append(m)
print(f"  {len(models)} models loaded")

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

# ── Build tasks ──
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
print(f"Cal: {len(cal_tasks)}, Test: {len(test_tasks)}")

# ── Predict ──
def predict(tasks):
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
        delta = torch.stack([m(seqs_t, lid_t, meta_t) for m in models]).mean(0)
    return (lv_t + delta).clamp(0, 1)

cal_preds = predict(cal_tasks)
test_preds = predict(test_tasks)
cal_targets = torch.tensor([t[4] for t in cal_tasks], device=DEVICE)
test_targets = torch.tensor([t[4] for t in test_tasks], device=DEVICE)
cal_lids = torch.tensor([t[5] for t in cal_tasks], device=DEVICE)
test_lids = torch.tensor([t[5] for t in test_tasks], device=DEVICE)

# ── Analyze residuals ──
cal_residuals = (cal_targets - cal_preds)  # shape (N_cal,)
print(f"\n=== Residual Analysis ===")
print(f"  mean={cal_residuals.mean():.6f}  std={cal_residuals.std():.6f}")
print(f"  median={cal_residuals.median():.6f}")
print(f"  skew={(((cal_residuals - cal_residuals.mean())/cal_residuals.std())**3).mean():.3f}")
print(f"  kurtosis={(((cal_residuals - cal_residuals.mean())/cal_residuals.std())**4).mean():.3f}")
print(f"  min={cal_residuals.min():.6f}  max={cal_residuals.max():.6f}")
print(f"  |r| > 0.02: {(cal_residuals.abs() > 0.02).sum().item()} / {len(cal_residuals)}")
print(f"  |r| > 0.05: {(cal_residuals.abs() > 0.05).sum().item()} / {len(cal_residuals)}")

# Baseline
print(f"\n=== Baseline: Gaussian sigma=0.011 ===")
BIN_EDGES_T = torch.linspace(0, 1, N_BINS + 1, device=DEVICE)
BIN_CENTERS = (BIN_EDGES_T[:-1] + BIN_EDGES_T[1:]) / 2

pmfs_base = truncnorm_pmf_batch(test_preds, torch.full_like(test_preds, 0.011))
med_base, mean_base, nlls_base = compute_nll(pmfs_base, test_targets)
print(f"  test NLL: med={med_base:.4f}  mean={mean_base:.4f}")


# ══════════════════════════════════════════════════════════════════
# Strategy A: Global Residual KDE → PMF
# ══════════════════════════════════════════════════════════════════
print(f"\n=== Strategy A: Residual KDE PMF ===")

def residual_kde_pmf(preds, residuals, bandwidth, max_residuals=500):
    """Create PMF by shifting a KDE of residuals to each prediction.

    For prediction mu_i, the PMF at bin j ∝ KDE(bin_center_j - mu_i)
    where KDE is fitted on the cal set residuals.
    Subsamples residuals to max_residuals for memory efficiency.
    """
    N = len(preds)
    # Subsample residuals if too many
    if len(residuals) > max_residuals:
        idx = torch.randperm(len(residuals), device=residuals.device)[:max_residuals]
        res_sub = residuals[idx]
    else:
        res_sub = residuals
    N_res = len(res_sub)

    # Precompute on CPU to save GPU memory, then move back
    # Actually, let's just use very small chunks
    chunk_size = 64
    all_pmfs = []
    for start in range(0, N, chunk_size):
        end = min(start + chunk_size, N)
        mu = preds[start:end]  # (chunk,)
        relative_bins = BIN_CENTERS.unsqueeze(0) - mu.unsqueeze(1)  # (chunk, 1000)

        # (chunk, 1000, 1) - (1, 1, N_res)
        diff = relative_bins.unsqueeze(2) - res_sub.unsqueeze(0).unsqueeze(0)
        kernel = torch.exp(-0.5 * (diff / bandwidth) ** 2)
        density = kernel.mean(dim=2)  # (chunk, 1000)

        density = density.clamp(min=1e-10)
        pmf = density / density.sum(dim=1, keepdim=True)
        all_pmfs.append(pmf)
        del diff, kernel, density  # free memory

    return torch.cat(all_pmfs)

# Grid search bandwidth on cal set (use leave-one-out or just eval on cal)
# To avoid overfitting, we split cal into cal_fit (for residuals) and cal_eval
N_cal = len(cal_residuals)
perm_cal = torch.randperm(N_cal, device=DEVICE)
n_fit = N_cal * 2 // 3
cal_fit_idx = perm_cal[:n_fit]
cal_eval_idx = perm_cal[n_fit:]

residuals_fit = cal_residuals[cal_fit_idx]
preds_eval = cal_preds[cal_eval_idx]
targets_eval = cal_targets[cal_eval_idx]

print(f"  Cal split: fit={n_fit}, eval={N_cal - n_fit}")
best_A = (999, 0.011)
for bw in [0.005, 0.007, 0.008, 0.009, 0.010, 0.011, 0.012, 0.013, 0.015]:
    pmfs = residual_kde_pmf(preds_eval, residuals_fit, bw)
    med, mean, _ = compute_nll(pmfs, targets_eval)
    marker = " *" if med < best_A[0] else ""
    if med < best_A[0]: best_A = (med, bw)
    print(f"  bw={bw:.3f}  cal_eval NLL: med={med:.4f}  mean={mean:.4f}{marker}")

# Evaluate best on test
pmfs_A = residual_kde_pmf(test_preds, cal_residuals, best_A[1])
med_A, mean_A, _ = compute_nll(pmfs_A, test_targets)
print(f"  Best bw={best_A[1]}  test NLL: med={med_A:.4f}  mean={mean_A:.4f}")
print(f"  vs baseline:         med={med_base:.4f}  (delta={med_A-med_base:+.4f})")


# ══════════════════════════════════════════════════════════════════
# Strategy B: Asymmetric Gaussian (split sigma)
# ══════════════════════════════════════════════════════════════════
print(f"\n=== Strategy B: Asymmetric Gaussian ===")

# Fit separate sigma for positive and negative residuals
pos_res = cal_residuals[cal_residuals >= 0]
neg_res = cal_residuals[cal_residuals < 0]
sigma_right = pos_res.std().item()
sigma_left = (-neg_res).std().item()
print(f"  sigma_left={sigma_left:.5f}  sigma_right={sigma_right:.5f}  (n+={len(pos_res)}, n-={len(neg_res)})")

def asymmetric_gaussian_pmf(preds, sigma_l, sigma_r):
    """Asymmetric (split) Gaussian: different sigma for left and right tails."""
    # CDF approach: left half uses sigma_l, right half uses sigma_r
    edges = BIN_EDGES_T.unsqueeze(0)  # (1, 1001)
    mu = preds.unsqueeze(1)  # (N, 1)
    diff = edges - mu

    # Left side (diff < 0): use sigma_l
    # Right side (diff >= 0): use sigma_r
    sigma = torch.where(diff < 0, sigma_l, sigma_r)
    z = diff / sigma
    cdf = 0.5 * (1 + torch.erf(z / 1.4142135623730951))

    # The asymmetric CDF needs scaling: left side CDF at mu should be
    # sigma_l / (sigma_l + sigma_r), not 0.5
    # Actually, for a proper split normal, the PDF is:
    # f(x) = sqrt(2/pi) / (sigma_l + sigma_r) * exp(-0.5 * ((x-mu)/sigma_l)^2) for x < mu
    # f(x) = sqrt(2/pi) / (sigma_l + sigma_r) * exp(-0.5 * ((x-mu)/sigma_r)^2) for x >= mu
    # Let's just compute PDF at bin centers directly

    centers = BIN_CENTERS.unsqueeze(0)  # (1, 1000)
    diff_c = centers - mu
    sigma_c = torch.where(diff_c < 0, sigma_l, sigma_r)
    pdf = torch.exp(-0.5 * (diff_c / sigma_c) ** 2) / sigma_c

    # Truncate to [0,1] and normalize
    pdf = pdf.clamp(min=1e-10)
    pmf = pdf / pdf.sum(dim=1, keepdim=True)
    return pmf

# Grid search over scaled sigma_l, sigma_r
best_B = (999, 1.0, 1.0)
for sl_scale in [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.5]:
    for sr_scale in [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.5]:
        sl = sigma_left * sl_scale
        sr = sigma_right * sr_scale
        pmfs = asymmetric_gaussian_pmf(preds_eval, sl, sr)
        med, _, _ = compute_nll(pmfs, targets_eval)
        if med < best_B[0]:
            best_B = (med, sl_scale, sr_scale)

sl_best = sigma_left * best_B[1]
sr_best = sigma_right * best_B[2]
print(f"  Best: sigma_l={sl_best:.5f} (x{best_B[1]})  sigma_r={sr_best:.5f} (x{best_B[2]})")

pmfs_B = asymmetric_gaussian_pmf(test_preds, sl_best, sr_best)
med_B, mean_B, _ = compute_nll(pmfs_B, test_targets)
print(f"  test NLL: med={med_B:.4f}  mean={mean_B:.4f}")
print(f"  vs baseline: med={med_base:.4f}  (delta={med_B-med_base:+.4f})")


# ══════════════════════════════════════════════════════════════════
# Strategy C: Mu-dependent sigma
# ══════════════════════════════════════════════════════════════════
print(f"\n=== Strategy C: Mu-dependent sigma ===")
# Sigma might depend on prediction value: predictions near 0 or 1 are bounded
# so their errors should be smaller

# Bin predictions into groups and compute sigma per group
cal_abs_res = cal_residuals.abs()
for n_groups in [3, 5]:
    edges_g = torch.linspace(0, 1, n_groups + 1, device=DEVICE)
    print(f"\n  {n_groups} groups:")
    for g in range(n_groups):
        mask = (cal_preds >= edges_g[g]) & (cal_preds < edges_g[g+1])
        if mask.sum() < 10: continue
        grp_std = cal_residuals[mask].std().item()
        grp_mae = cal_abs_res[mask].mean().item()
        print(f"    mu in [{edges_g[g]:.2f}, {edges_g[g+1]:.2f}): "
              f"n={mask.sum().item():4d}  std={grp_std:.5f}  mae={grp_mae:.5f}")

# Fit linear model: sigma = a * mu + b  (or sigma = a * mu * (1-mu) + b)
# Use cal set
best_C = (999, 0.0, 0.011)
for a in np.arange(-0.02, 0.03, 0.005):
    for b in np.arange(0.005, 0.020, 0.001):
        sigmas = (a * preds_eval + b).clamp(0.003, 0.05)
        pmfs = truncnorm_pmf_batch(preds_eval, sigmas)
        med, _, _ = compute_nll(pmfs, targets_eval)
        if med < best_C[0]:
            best_C = (med, a, b)

print(f"\n  Best linear: sigma = {best_C[1]:.3f}*mu + {best_C[2]:.3f}")
sigmas_C_test = (best_C[1] * test_preds + best_C[2]).clamp(0.003, 0.05)
pmfs_C = truncnorm_pmf_batch(test_preds, sigmas_C_test)
med_C, mean_C, _ = compute_nll(pmfs_C, test_targets)
print(f"  test NLL: med={med_C:.4f}  mean={mean_C:.4f}")
print(f"  vs baseline: med={med_base:.4f}  (delta={med_C-med_base:+.4f})")

# Also try sigma = a * mu * (1-mu) + b  (parabolic: max uncertainty in middle)
best_C2 = (999, 0.0, 0.011)
for a in np.arange(-0.05, 0.10, 0.01):
    for b in np.arange(0.005, 0.018, 0.001):
        x = preds_eval * (1 - preds_eval)  # max at 0.5
        sigmas = (a * x + b).clamp(0.003, 0.05)
        pmfs = truncnorm_pmf_batch(preds_eval, sigmas)
        med, _, _ = compute_nll(pmfs, targets_eval)
        if med < best_C2[0]:
            best_C2 = (med, a, b)

print(f"  Best parabolic: sigma = {best_C2[1]:.3f}*mu*(1-mu) + {best_C2[2]:.3f}")
x_test = test_preds * (1 - test_preds)
sigmas_C2_test = (best_C2[1] * x_test + best_C2[2]).clamp(0.003, 0.05)
pmfs_C2 = truncnorm_pmf_batch(test_preds, sigmas_C2_test)
med_C2, mean_C2, _ = compute_nll(pmfs_C2, test_targets)
print(f"  test NLL: med={med_C2:.4f}  mean={mean_C2:.4f}")
print(f"  vs baseline: med={med_base:.4f}  (delta={med_C2-med_base:+.4f})")


# ══════════════════════════════════════════════════════════════════
# Strategy D: Conformal quantile bands → PMF
# ══════════════════════════════════════════════════════════════════
print(f"\n=== Strategy D: Conformal Prediction Bands ===")
# Standard conformal: use nonconformity scores s_i = |y_i - mu_i|
# The sorted scores give quantile thresholds
# For PMF: use a distribution whose width matches conformal coverage

cal_scores = cal_residuals.abs()  # nonconformity scores
sorted_scores = torch.sort(cal_scores)[0]

# Conformal coverage at various levels
for alpha in [0.1, 0.2, 0.5, 0.8, 0.9, 0.95]:
    q_idx = int(np.ceil((1 - alpha) * (len(sorted_scores) + 1))) - 1
    q_idx = min(q_idx, len(sorted_scores) - 1)
    q_val = sorted_scores[q_idx].item()
    # Coverage = fraction of test set within [-q, +q] of prediction
    coverage = ((test_targets - test_preds).abs() <= q_val).float().mean().item()
    print(f"  alpha={alpha:.2f}  q={q_val:.5f}  actual coverage={coverage:.3f}")

# Use conformal quantiles to set sigma:
# If we want 68% coverage (1-sigma Gaussian), find the conformal quantile for 68%
# Then sigma ≈ q_68% (since for Gaussian, 68% within 1-sigma)
q68_idx = int(np.ceil(0.68 * (len(sorted_scores) + 1))) - 1
q68 = sorted_scores[min(q68_idx, len(sorted_scores)-1)].item()
print(f"\n  Conformal sigma (68% coverage): {q68:.5f}")
pmfs_D = truncnorm_pmf_batch(test_preds, torch.full_like(test_preds, q68))
med_D, mean_D, _ = compute_nll(pmfs_D, test_targets)
print(f"  test NLL: med={med_D:.4f}  mean={mean_D:.4f}")
print(f"  vs baseline: med={med_base:.4f}  (delta={med_D-med_base:+.4f})")

# Sweep conformal-derived sigma
best_D = (999, 0.0)
for pct in np.arange(0.50, 0.95, 0.02):
    q_idx = int(np.ceil(pct * (len(sorted_scores) + 1))) - 1
    q_val = sorted_scores[min(q_idx, len(sorted_scores)-1)].item()
    pmfs = truncnorm_pmf_batch(preds_eval, torch.full_like(preds_eval, q_val))
    med, _, _ = compute_nll(pmfs, targets_eval)
    if med < best_D[0]:
        best_D = (med, pct)

pct_best = best_D[1]
q_idx = int(np.ceil(pct_best * (len(sorted_scores) + 1))) - 1
q_best = sorted_scores[min(q_idx, len(sorted_scores)-1)].item()
print(f"  Best: pct={pct_best:.2f}  sigma={q_best:.5f}")
pmfs_D2 = truncnorm_pmf_batch(test_preds, torch.full_like(test_preds, q_best))
med_D2, mean_D2, _ = compute_nll(pmfs_D2, test_targets)
print(f"  test NLL: med={med_D2:.4f}  mean={mean_D2:.4f}")
print(f"  vs baseline: med={med_base:.4f}  (delta={med_D2-med_base:+.4f})")


# ══════════════════════════════════════════════════════════════════
# Strategy E: Blend KDE + Gaussian
# ══════════════════════════════════════════════════════════════════
print(f"\n=== Strategy E: Blend KDE + Gaussian ===")
# Maybe the empirical distribution adds info that Gaussian misses
# PMF = alpha * Gaussian + (1-alpha) * KDE
best_E = (999, 0.0, 0.0, 0.0)
for bw in [0.008, 0.010, 0.012]:
    kde_pmfs = residual_kde_pmf(preds_eval, residuals_fit, bw)
    for sigma in [0.010, 0.011, 0.012]:
        gauss_pmfs = truncnorm_pmf_batch(preds_eval, torch.full_like(preds_eval, sigma))
        for alpha in [0.6, 0.7, 0.8, 0.9, 0.95]:
            blended = alpha * gauss_pmfs + (1 - alpha) * kde_pmfs
            blended = blended / blended.sum(dim=1, keepdim=True)
            med, _, _ = compute_nll(blended, targets_eval)
            if med < best_E[0]:
                best_E = (med, alpha, sigma, bw)

alpha_E, sigma_E, bw_E = best_E[1], best_E[2], best_E[3]
print(f"  Best: alpha={alpha_E}  sigma={sigma_E}  bw={bw_E}")
kde_test = residual_kde_pmf(test_preds, cal_residuals, bw_E)
gauss_test = truncnorm_pmf_batch(test_preds, torch.full_like(test_preds, sigma_E))
pmfs_E = alpha_E * gauss_test + (1 - alpha_E) * kde_test
pmfs_E = pmfs_E / pmfs_E.sum(dim=1, keepdim=True)
med_E, mean_E, _ = compute_nll(pmfs_E, test_targets)
print(f"  test NLL: med={med_E:.4f}  mean={mean_E:.4f}")
print(f"  vs baseline: med={med_base:.4f}  (delta={med_E-med_base:+.4f})")


# ══════════════════════════════════════════════════════════════════
# Strategy F: Mixture with very small uniform (finer grid)
# ══════════════════════════════════════════════════════════════════
print(f"\n=== Strategy F: Fine-grained Gaussian + Uniform ===")
uniform_pmf = torch.ones(N_BINS, device=DEVICE) / N_BINS
best_F = (999, 0.0, 0.0)
for sigma in np.arange(0.009, 0.014, 0.0005):
    base = truncnorm_pmf_batch(preds_eval, torch.full_like(preds_eval, sigma))
    for eps in [0.0001, 0.0003, 0.0005, 0.001, 0.002, 0.003, 0.005]:
        mixed = (1 - eps) * base + eps * uniform_pmf.unsqueeze(0)
        mixed = mixed / mixed.sum(dim=1, keepdim=True)
        med, _, _ = compute_nll(mixed, targets_eval)
        if med < best_F[0]:
            best_F = (med, sigma, eps)

print(f"  Best: sigma={best_F[1]:.4f}  eps={best_F[2]:.4f}")
base_F = truncnorm_pmf_batch(test_preds, torch.full_like(test_preds, best_F[1]))
pmfs_F = (1 - best_F[2]) * base_F + best_F[2] * uniform_pmf.unsqueeze(0)
pmfs_F = pmfs_F / pmfs_F.sum(dim=1, keepdim=True)
med_F, mean_F, _ = compute_nll(pmfs_F, test_targets)
print(f"  test NLL: med={med_F:.4f}  mean={mean_F:.4f}")
print(f"  vs baseline: med={med_base:.4f}  (delta={med_F-med_base:+.4f})")


# ══════════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print(f"{'SUMMARY':^60}")
print(f"{'='*60}")
results = [
    ("Baseline (Gauss s=0.011)", med_base, mean_base),
    ("A) Residual KDE", med_A, mean_A),
    ("B) Asymmetric Gaussian", med_B, mean_B),
    ("C) Linear sigma", med_C, mean_C),
    ("C2) Parabolic sigma", med_C2, mean_C2),
    ("D) Conformal sigma", med_D2, mean_D2),
    ("E) KDE+Gauss blend", med_E, mean_E),
    ("F) Fine Gauss+Uniform", med_F, mean_F),
]
results.sort(key=lambda x: x[1])
for name, med, mean in results:
    delta = med - med_base
    print(f"  {name:30s}  med={med:.4f}  mean={mean:.4f}  (delta={delta:+.4f})")

# ── Generate submission for best strategy ──
best_name, best_med, _ = results[0]
print(f"\nBest: {best_name} (med={best_med:.4f})")

if best_med < med_base:
    print("\nGenerating submission for best strategy...")
    eval_data, eval_learner = load_eval()
    def eval_predict():
        seqs, metas, lvs, lids_out = [], [], [], []
        for i, curve in enumerate(eval_data):
            obs_idx, obs_vals = get_observed(curve)
            lid = int(eval_learner[i]); vals = obs_vals.astype(np.float32); n = len(vals)
            raw = vals[-SEQ_LEN:] if n >= SEQ_LEN else np.concatenate([np.full(SEQ_LEN-n, vals[0], np.float32), vals])
            seqs.append(raw)
            metas.append([lid, min(n,50)/50.0, float(ANCHORS_f[obs_idx[-1]])/10000.0])
            lvs.append(float(raw[-1]))
            lids_out.append(lid)
        seqs_t = torch.from_numpy(np.stack(seqs)).to(DEVICE)
        meta_t = torch.from_numpy(np.array(metas, np.float32)).to(DEVICE)
        lid_t = meta_t[:,0].long()
        lv_t = torch.tensor(lvs, dtype=torch.float32, device=DEVICE)
        with torch.no_grad():
            delta = torch.stack([m(seqs_t, lid_t, meta_t) for m in models]).mean(0)
        return (lv_t + delta).clamp(0, 1), lids_out

    eval_preds, eval_lids = eval_predict()

    # Generate submission based on what won
    # If F won: fine Gaussian + uniform
    if "Fine Gauss" in best_name:
        base_eval = truncnorm_pmf_batch(eval_preds, torch.full_like(eval_preds, best_F[1]))
        pmfs_eval = (1 - best_F[2]) * base_eval + best_F[2] * uniform_pmf.unsqueeze(0)
        pmfs_eval = pmfs_eval / pmfs_eval.sum(dim=1, keepdim=True)
        make_submission(pmfs_eval.cpu().numpy(), "submissions/exp036_fine_gauss_uniform.csv")
        print("  Saved: exp036_fine_gauss_uniform.csv")
    elif "KDE" in best_name and "blend" not in best_name.lower():
        pmfs_eval = residual_kde_pmf(eval_preds, cal_residuals, best_A[1])
        make_submission(pmfs_eval.cpu().numpy(), "submissions/exp036_residual_kde.csv")
        print("  Saved: exp036_residual_kde.csv")
    elif "blend" in best_name.lower():
        kde_eval = residual_kde_pmf(eval_preds, cal_residuals, bw_E)
        gauss_eval = truncnorm_pmf_batch(eval_preds, torch.full_like(eval_preds, sigma_E))
        pmfs_eval = alpha_E * gauss_eval + (1 - alpha_E) * kde_eval
        pmfs_eval = pmfs_eval / pmfs_eval.sum(dim=1, keepdim=True)
        make_submission(pmfs_eval.cpu().numpy(), "submissions/exp036_kde_gauss_blend.csv")
        print("  Saved: exp036_kde_gauss_blend.csv")
    else:
        print("  (No submission generated — implement manually for this strategy)")
else:
    print("\nNo improvement over baseline — no submission generated.")

print(f"\nTotal time: {time.time()-t0:.0f}s")
