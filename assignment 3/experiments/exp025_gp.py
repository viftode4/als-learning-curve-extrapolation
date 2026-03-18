"""
EXP-025: Gaussian Process on learning curves (fixed).

Key insight from EXP-024: early anchor predictions (anchors 15-44) dominate
the median NLL because they're hard — curves are still steeply declining.
The GP is specifically good here: it gives wider uncertainty when data is sparse
and naturally extrapolates based on curve shape.

Fixes from v1:
- Use manually set reasonable hyperparameters (no estimation that collapses)
- Work in log(error_rate) space for better numerical behavior
- Correct context: pass all observed points, predict 16 anchor steps ahead
- Validate on full cal set with correct NLL computation
"""
import sys
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import warnings
warnings.filterwarnings("ignore")
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as C
import torch
from src.data import load_train, load_eval, get_observed, ANCHORS, N_BINS
from src.fast_knn import truncnorm_pmf_batch, compute_nll, DEVICE
from src.submit import make_submission

LOG_ANCH   = np.log1p(ANCHORS).astype(np.float64)
LOG_ANCH_N = LOG_ANCH / LOG_ANCH[-1]  # [0, 1]

# Fixed GP kernel — tuned manually for learning curve behavior:
# - length_scale=0.25: curves change smoothly over ~25% of the log-anchor range
# - amplitude=0.5: error rates typically vary by ~0.3-0.5 in log space
# - noise=0.003: small measurement noise
KERNEL = (C(0.25, "fixed")
          * Matern(length_scale=0.25, length_scale_bounds="fixed", nu=2.5)
          + WhiteKernel(noise_level=0.003, noise_level_bounds="fixed"))


def gp_predict_log(obs_idx, obs_vals, target_idx):
    """
    Fit GP in log(error_rate) space and predict at target_idx.
    Returns (mean_error_rate, std_error_rate) in original space.
    """
    # Work in log space for better behavior (learning curves are ~log-linear)
    X_train = LOG_ANCH_N[obs_idx].reshape(-1, 1)
    y_train  = np.log(np.maximum(obs_vals.astype(np.float64), 1e-6))
    X_test   = LOG_ANCH_N[[target_idx]].reshape(-1, 1)

    gp = GaussianProcessRegressor(
        kernel=KERNEL, n_restarts_optimizer=0, normalize_y=True, alpha=1e-6
    )
    try:
        gp.fit(X_train, y_train)
        mean_log, std_log = gp.predict(X_test, return_std=True)
        mean_log = float(mean_log[0]); std_log = float(std_log[0])

        # Convert from log space: if Y ~ N(m, s^2) in log space,
        # the error rate median ≈ exp(m), approx std ≈ exp(m)*s (for small s)
        mean_err = float(np.clip(np.exp(mean_log), 0.0, 1.0))
        std_err  = float(np.clip(np.exp(mean_log) * std_log, 0.002, 0.5))
        return mean_err, std_err
    except Exception:
        # Fallback: last observed value, moderate uncertainty
        return float(np.clip(obs_vals[-1], 0, 1)), 0.05


# ── Validate on cal set ───────────────────────────────────────────────────────
print("Loading training data for cal validation...")
data, learner = load_train()
rng = np.random.default_rng(42)
_, cal_idx, _ = [], [], []
train_idx, cal_idx_list, test_idx = [], [], []
for lid in range(12):
    mask = np.where(learner == lid)[0]
    perm = rng.permutation(mask)
    n = len(perm); nt = int(n * 0.15)
    test_idx.extend(perm[:nt]); cal_idx_list.extend(perm[nt:2*nt])
cal_idx = np.array(cal_idx_list)
print(f"Cal set: {len(cal_idx)} curves")

print("Running GP on cal set...")
ca_means, ca_stds, ca_targets = [], [], []
for ci in cal_idx:
    curve = data[ci]
    valid = np.where(~np.isnan(curve))[0]
    if len(valid) < 17: continue
    # Mirror CNN cal set: context = first len(valid)-16 obs,
    # target = 16 anchor steps ahead of last context point
    ep = len(valid) - 16
    kept = valid[:ep]
    ti = int(kept[-1]) + 16
    if ti >= 137 or np.isnan(curve[ti]): continue

    obs_vals = curve[kept].astype(np.float64)
    mean, std = gp_predict_log(kept, obs_vals, ti)
    ca_means.append(mean); ca_stds.append(std)
    ca_targets.append(float(curve[ti]))

ca_m_t   = torch.tensor(ca_means,   dtype=torch.float32, device=DEVICE)
ca_s_t   = torch.tensor(ca_stds,    dtype=torch.float32, device=DEVICE)
ca_tgt_t = torch.tensor(ca_targets, dtype=torch.float32, device=DEVICE)
print(f"Cal: {len(ca_means)} examples")
print(f"  mean: min={ca_m_t.min():.4f}  max={ca_m_t.max():.4f}  mean={ca_m_t.mean():.4f}")
print(f"  std:  min={ca_s_t.min():.4f}  max={ca_s_t.max():.4f}  median={ca_s_t.median():.4f}")

# Calibrate std scale on cal set
print("\nCalibrating GP std scale...")
best_scale, best_nll = 1.0, 999
for scale in [0.3, 0.5, 0.7, 0.8, 0.9, 1.0, 1.2, 1.5, 2.0, 3.0]:
    try:
        pmfs = truncnorm_pmf_batch(ca_m_t, torch.clamp(ca_s_t * scale, min=0.002))
        nll, _, _ = compute_nll(pmfs, ca_tgt_t)
        print(f"  scale={scale:.1f}  cal NLL={nll:.4f}")
        if nll < best_nll: best_nll = nll; best_scale = scale
    except Exception as e:
        print(f"  scale={scale:.1f}  ERROR: {e}")

print(f"\nGP best scale={best_scale:.1f}  cal NLL={best_nll:.4f}")

# Compare to CNN baseline
print("EXP-016 cal NLL baseline (global σ=0.011): ~3.80")

# ── Generate eval submission ──────────────────────────────────────────────────
eval_data, eval_learner = load_eval()
print(f"\nGenerating GP predictions for {len(eval_data)} eval curves...")

eval_means, eval_stds = [], []
for i, curve in enumerate(eval_data):
    obs_idx, obs_vals = get_observed(curve)
    tgt_idx = min(int(obs_idx[-1]) + 16, len(ANCHORS) - 1)
    mean, std = gp_predict_log(obs_idx, obs_vals, tgt_idx)
    eval_means.append(mean)
    eval_stds.append(std * best_scale)
    if i % 200 == 0:
        print(f"  [{i}/{len(eval_data)}]")

ev_m_t = torch.tensor(eval_means, dtype=torch.float32, device=DEVICE)
ev_s_t = torch.clamp(torch.tensor(eval_stds, dtype=torch.float32, device=DEVICE), min=0.002)
pmfs = truncnorm_pmf_batch(ev_m_t, ev_s_t)

out = "submissions/exp025_gp.csv"
make_submission(pmfs.cpu().numpy(), out)
print(f"\nEval stats:")
print(f"  mean: min={ev_m_t.min():.4f}  max={ev_m_t.max():.4f}")
print(f"  std:  min={ev_s_t.min():.4f}  max={ev_s_t.max():.4f}  median={ev_s_t.median():.4f}")
print(f"\nGP cal NLL: {best_nll:.4f}  (EXP-016 baseline ~3.80)")
print(f"Saved: {out}")
