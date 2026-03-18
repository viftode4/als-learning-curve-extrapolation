"""EXP-005: Conformal sigma calibration with 3-way split."""
import sys, io, time
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from scipy.optimize import curve_fit
from src.data import load_train, ANCHORS, N_BINS, BIN_EDGES
from src.fast_knn import truncnorm_pmf_batch, compute_nll, DEVICE

t0 = time.time()
data, learner = load_train()

# === 3-way stratified split ===
rng = np.random.default_rng(42)
train_idx, cal_idx, test_idx = [], [], []
for lid in range(12):
    mask = np.where(learner == lid)[0]
    perm = rng.permutation(mask)
    n = len(perm)
    n_cal = int(n * 0.15)
    n_test = int(n * 0.15)
    test_idx.extend(perm[:n_test])
    cal_idx.extend(perm[n_test:n_test + n_cal])
    train_idx.extend(perm[n_test + n_cal:])
train_idx, cal_idx, test_idx = np.array(train_idx), np.array(cal_idx), np.array(test_idx)
print(f"Split: train={len(train_idx)} cal={len(cal_idx)} test={len(test_idx)}")


def simulate_eval(curve):
    valid = np.where(~np.isnan(curve))[0]
    if len(valid) < 17:
        return None
    kept = valid[:-16]
    target_idx = kept[-1] + 16
    if target_idx >= 137 or np.isnan(curve[target_idx]):
        return None
    return kept, curve[kept], target_idx, curve[target_idx]


def pow2_func(x, a, b, c):
    return a * x ** (-b) + c


def predict_ensemble(obs_idx, obs_vals, target_idx, w_lin=0.5, n_lin=10):
    x_obs = ANCHORS[obs_idx].astype(float)
    x_pred = float(ANCHORS[target_idx])

    # pow2
    p0 = [1.0, 0.5, np.clip(obs_vals[-1], -0.09, 1.09)]
    try:
        popt, _ = curve_fit(pow2_func, x_obs, obs_vals,
                            p0=p0, bounds=([0, 0, -0.1], [100, 5, 1.1]), maxfev=5000)
        y_pow2 = np.clip(pow2_func(x_pred, *popt), 0.0, 1.0)
        res = obs_vals - pow2_func(x_obs, *popt)
        fit_rmse = np.sqrt(np.mean(res ** 2))
    except Exception:
        y_pow2 = obs_vals[-1]
        fit_rmse = 0.05

    # last-N linear in log-x
    n = min(n_lin, len(obs_idx))
    xl = np.log(ANCHORS[obs_idx[-n:]].astype(float))
    yl = obs_vals[-n:]
    coeffs = np.polyfit(xl, yl, 1)
    y_lin = np.clip(np.polyval(coeffs, np.log(x_pred)), 0.0, 1.0)

    y_ens = w_lin * y_lin + (1 - w_lin) * y_pow2
    return y_ens, fit_rmse, len(obs_idx), obs_vals[-1], coeffs[0]


def run_on_split(indices, label):
    preds, targets, features = [], [], []
    for i in indices:
        task = simulate_eval(data[i])
        if task is None:
            continue
        obs_idx, obs_vals, target_idx, target_val = task
        y_ens, rmse, clen, lval, slope = predict_ensemble(obs_idx, obs_vals, target_idx)
        preds.append(y_ens)
        targets.append(target_val)
        features.append([rmse, clen, lval, slope, learner[i]])
    preds = np.array(preds, dtype=np.float32)
    targets = np.array(targets, dtype=np.float32)
    features = np.array(features)
    abs_errors = np.abs(preds - targets)
    print(f"{label}: n={len(preds)}, MAE={abs_errors.mean():.4f}, "
          f"p50={np.percentile(abs_errors, 50):.4f}, "
          f"p75={np.percentile(abs_errors, 75):.4f}, "
          f"p90={np.percentile(abs_errors, 90):.4f}")
    return preds, targets, features, abs_errors


# === Run on cal and test ===
cal_preds, cal_targets, cal_feat, cal_err = run_on_split(cal_idx, "CAL")
test_preds, test_targets, test_feat, test_err = run_on_split(test_idx, "TEST")

cal_preds_t = torch.from_numpy(cal_preds).to(DEVICE)
cal_targets_t = torch.from_numpy(cal_targets).to(DEVICE)
test_preds_t = torch.from_numpy(test_preds).to(DEVICE)
test_targets_t = torch.from_numpy(test_targets).to(DEVICE)

# === Error analysis ===
print("\n=== Error correlations (cal set) ===")
for j, name in enumerate(["fit_rmse", "curve_len", "last_val", "slope", "learner"]):
    corr = np.corrcoef(cal_feat[:, j], cal_err)[0, 1]
    print(f"  corr(|error|, {name}) = {corr:.3f}")

# === 1. Fixed sigma baseline (on both cal and test) ===
print("\n=== Fixed sigma ===")
print(f"{'sigma':>8}  {'cal_med':>8}  {'cal_mean':>9}  {'test_med':>9}  {'test_mean':>10}")
for s in [0.015, 0.018, 0.020, 0.022, 0.025, 0.030]:
    pmf_c = truncnorm_pmf_batch(cal_preds_t, torch.full_like(cal_preds_t, s))
    mc, nc, _ = compute_nll(pmf_c, cal_targets_t)
    pmf_t = truncnorm_pmf_batch(test_preds_t, torch.full_like(test_preds_t, s))
    mt, nt, _ = compute_nll(pmf_t, test_targets_t)
    print(f"  {s:.3f}    {mc:.3f}     {nc:.3f}      {mt:.3f}       {nt:.3f}")

# === 2. Conformal: use cal error percentile as sigma ===
print("\n=== Conformal sigma (cal percentile -> test) ===")
for pct in [50, 60, 68, 75, 80, 85]:
    sigma_conf = np.percentile(cal_err, pct)
    pmf_t = truncnorm_pmf_batch(test_preds_t, torch.full_like(test_preds_t, sigma_conf))
    mt, nt, _ = compute_nll(pmf_t, test_targets_t)
    print(f"  cal_p{pct:02d} sigma={sigma_conf:.4f}  test_NLL={mt:.3f} (mean={nt:.3f})")

# === 3. Adaptive sigma = alpha * fit_rmse + beta ===
# Tune on cal, evaluate on test
print("\n=== Adaptive sigma: alpha*rmse + beta ===")
best_cal = (999, 0, 0)
for alpha in [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0]:
    for beta in [0.008, 0.010, 0.012, 0.015, 0.018, 0.020, 0.025]:
        sigmas = np.maximum(alpha * cal_feat[:, 0] + beta, 0.005).astype(np.float32)
        sigmas_t = torch.from_numpy(sigmas).to(DEVICE)
        pmfs = truncnorm_pmf_batch(cal_preds_t, sigmas_t)
        mc, _, _ = compute_nll(pmfs, cal_targets_t)
        if mc < best_cal[0]:
            best_cal = (mc, alpha, beta)

alpha, beta = best_cal[1], best_cal[2]
print(f"  Best on cal: NLL={best_cal[0]:.3f} @ alpha={alpha}, beta={beta}")
# Apply to test
sigmas = np.maximum(alpha * test_feat[:, 0] + beta, 0.005).astype(np.float32)
pmfs = truncnorm_pmf_batch(test_preds_t, torch.from_numpy(sigmas).to(DEVICE))
mt, nt, _ = compute_nll(pmfs, test_targets_t)
print(f"  On test: NLL={mt:.3f} (mean={nt:.3f})")

# === 4. Two-component: fixed narrow + conformal wide ===
print("\n=== Mixture: w*narrow + (1-w)*wide ===")
best_mix = (999, 0, 0, 0)
for s_narrow in [0.012, 0.015, 0.018]:
    for s_wide in [0.04, 0.06, 0.08, 0.10]:
        for w in [0.6, 0.7, 0.8, 0.9]:
            pmf_n = truncnorm_pmf_batch(cal_preds_t, torch.full_like(cal_preds_t, s_narrow))
            pmf_w = truncnorm_pmf_batch(cal_preds_t, torch.full_like(cal_preds_t, s_wide))
            pmf = w * pmf_n + (1 - w) * pmf_w
            pmf = pmf / pmf.sum(dim=1, keepdim=True)
            mc, _, _ = compute_nll(pmf, cal_targets_t)
            if mc < best_mix[0]:
                best_mix = (mc, s_narrow, s_wide, w)

sn, sw, wt = best_mix[1], best_mix[2], best_mix[3]
print(f"  Best on cal: NLL={best_mix[0]:.3f} @ narrow={sn}, wide={sw}, w={wt}")
pmf_n = truncnorm_pmf_batch(test_preds_t, torch.full_like(test_preds_t, sn))
pmf_w = truncnorm_pmf_batch(test_preds_t, torch.full_like(test_preds_t, sw))
pmf = wt * pmf_n + (1 - wt) * pmf_w
pmf = pmf / pmf.sum(dim=1, keepdim=True)
mt, nt, _ = compute_nll(pmf, test_targets_t)
print(f"  On test: NLL={mt:.3f} (mean={nt:.3f})")

# === 5. Ensemble weight tuning (also on cal) ===
print("\n=== Ensemble weight + sigma tuning ===")
best_ens = (999, 0, 0, 0)
for w_lin in [0.3, 0.4, 0.5, 0.6, 0.7]:
    for n_lin in [6, 8, 10, 12]:
        preds_c = []
        for i in cal_idx:
            task = simulate_eval(data[i])
            if task is None:
                continue
            obs_idx, obs_vals, target_idx, target_val = task
            y, _, _, _, _ = predict_ensemble(obs_idx, obs_vals, target_idx, w_lin=w_lin, n_lin=n_lin)
            preds_c.append(y)
        preds_c_t = torch.tensor(preds_c, dtype=torch.float32, device=DEVICE)
        for s in [0.018, 0.020, 0.022]:
            pmfs = truncnorm_pmf_batch(preds_c_t, torch.full_like(preds_c_t, s))
            mc, _, _ = compute_nll(pmfs, cal_targets_t)
            if mc < best_ens[0]:
                best_ens = (mc, w_lin, n_lin, s)

w_lin, n_lin, sigma = best_ens[1], best_ens[2], best_ens[3]
print(f"  Best on cal: NLL={best_ens[0]:.3f} @ w_lin={w_lin}, n_lin={n_lin}, sigma={sigma}")
# Apply to test
preds_test2 = []
for i in test_idx:
    task = simulate_eval(data[i])
    if task is None:
        continue
    obs_idx, obs_vals, target_idx, target_val = task
    y, _, _, _, _ = predict_ensemble(obs_idx, obs_vals, target_idx, w_lin=w_lin, n_lin=n_lin)
    preds_test2.append(y)
preds_test2_t = torch.tensor(preds_test2, dtype=torch.float32, device=DEVICE)
pmfs = truncnorm_pmf_batch(preds_test2_t, torch.full_like(preds_test2_t, sigma))
mt, nt, _ = compute_nll(pmfs, test_targets_t)
print(f"  On test: NLL={mt:.3f} (mean={nt:.3f})")

print(f"\nDone in {time.time() - t0:.1f}s")
