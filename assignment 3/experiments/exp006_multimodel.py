"""EXP-006: Multi-model stacking — fit several parametric models, combine predictions."""
import sys, io, time
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from scipy.optimize import curve_fit
from src.data import load_train, load_eval, get_observed, ANCHORS
from src.fast_knn import truncnorm_pmf_batch, compute_nll, DEVICE
from src.submit import make_submission

t0 = time.time()


# === Parametric models ===
def pow2(x, a, b, c):
    return a * x ** (-b) + c

def pow3(x, a, b, alpha, c):
    return a * x ** (-b) + alpha * x ** (-c)

def exp_decay(x, a, b, c):
    return a * np.exp(-b * x) + c

def log_power(x, a, b, c):
    return a / (1 + b * np.log(x)) + c

def ilog2(x, a, b, c):
    return a - b * np.log(x) + c * np.log(x) ** 2


MODELS = {
    "pow2": (pow2, [1.0, 0.5, 0.1], ([0, 0, -0.1], [100, 5, 1.1])),
    "pow3": (pow3, [1.0, 0.5, 0.5, 1.0], ([0, 0, -1, 0], [100, 5, 100, 5])),
    "exp_decay": (exp_decay, [0.5, 0.0001, 0.1], ([0, 0, -0.1], [10, 1, 1.1])),
    "log_power": (log_power, [1.0, 0.1, 0.1], ([-10, 0, -0.5], [10, 100, 1.5])),
    "ilog2": (ilog2, [0.5, 0.1, 0.001], ([-2, -2, -0.5], [2, 2, 0.5])),
}


def fit_model(name, obs_idx, obs_vals, target_idx):
    func, p0, bounds = MODELS[name]
    x_obs = ANCHORS[obs_idx].astype(float)
    x_pred = float(ANCHORS[target_idx])
    p0 = list(p0)
    # Adjust initial asymptote
    if name in ("pow2", "exp_decay", "log_power"):
        p0[-1] = np.clip(obs_vals[-1], bounds[0][-1] + 0.01, bounds[1][-1] - 0.01)
    try:
        popt, _ = curve_fit(func, x_obs, obs_vals, p0=p0, bounds=bounds, maxfev=5000)
        y_pred = np.clip(func(x_pred, *popt), 0.0, 1.0)
        residuals = obs_vals - func(x_obs, *popt)
        rmse = np.sqrt(np.mean(residuals ** 2))
        return y_pred, rmse
    except Exception:
        return None, None


def predict_all_models(obs_idx, obs_vals, target_idx):
    """Fit all models, return dict of (pred, rmse) per model."""
    results = {}
    for name in MODELS:
        pred, rmse = fit_model(name, obs_idx, obs_vals, target_idx)
        if pred is not None:
            results[name] = (pred, rmse)
    return results


def linear_extrap(obs_idx, obs_vals, target_idx, n=10):
    n = min(n, len(obs_idx))
    x = np.log(ANCHORS[obs_idx[-n:]].astype(float))
    y = obs_vals[-n:]
    coeffs = np.polyfit(x, y, 1)
    return np.clip(np.polyval(coeffs, np.log(float(ANCHORS[target_idx]))), 0.0, 1.0)


# === Data setup ===
data, learner = load_train()
rng = np.random.default_rng(42)
train_idx, cal_idx, test_idx = [], [], []
for lid in range(12):
    mask = np.where(learner == lid)[0]
    perm = rng.permutation(mask)
    n = len(perm)
    n_t = int(n * 0.15)
    test_idx.extend(perm[:n_t])
    cal_idx.extend(perm[n_t:2 * n_t])
    train_idx.extend(perm[2 * n_t:])
train_idx, cal_idx, test_idx = map(np.array, [train_idx, cal_idx, test_idx])


def simulate_eval(curve):
    valid = np.where(~np.isnan(curve))[0]
    if len(valid) < 17:
        return None
    kept = valid[:-16]
    target_idx = kept[-1] + 16
    if target_idx >= 137 or np.isnan(curve[target_idx]):
        return None
    return kept, curve[kept], target_idx, curve[target_idx]


def evaluate_split(indices, label):
    """Fit all models on a split, collect predictions."""
    all_model_preds = {name: [] for name in MODELS}
    all_model_preds["linear"] = []
    targets = []
    valid_mask = []

    for i in indices:
        task = simulate_eval(data[i])
        if task is None:
            valid_mask.append(False)
            continue
        valid_mask.append(True)
        obs_idx, obs_vals, target_idx, target_val = task
        targets.append(target_val)

        results = predict_all_models(obs_idx, obs_vals, target_idx)
        for name in MODELS:
            if name in results:
                all_model_preds[name].append(results[name][0])
            else:
                all_model_preds[name].append(np.nan)

        all_model_preds["linear"].append(linear_extrap(obs_idx, obs_vals, target_idx))

    targets = np.array(targets, dtype=np.float32)
    for name in all_model_preds:
        all_model_preds[name] = np.array(all_model_preds[name], dtype=np.float32)

    print(f"\n{label}: {len(targets)} tasks")
    for name in all_model_preds:
        preds = all_model_preds[name]
        valid = ~np.isnan(preds)
        mae = np.mean(np.abs(preds[valid] - targets[valid]))
        fail_rate = 1 - valid.mean()
        print(f"  {name:12s}: MAE={mae:.4f}  fails={fail_rate:.1%}")

    return all_model_preds, targets


# === Evaluate on cal and test ===
cal_preds, cal_targets = evaluate_split(cal_idx, "CAL")
test_preds, test_targets = evaluate_split(test_idx, "TEST")

cal_targets_t = torch.from_numpy(cal_targets).to(DEVICE)
test_targets_t = torch.from_numpy(test_targets).to(DEVICE)

# === Stacking: find best weighted combination on cal ===
print("\n=== Stacking: grid search weights on cal ===")
model_names = ["pow2", "exp_decay", "log_power", "linear"]  # skip pow3/ilog2 if high fail rate

# Fill NaN with pow2 prediction (most reliable)
for name in model_names:
    nan_mask = np.isnan(cal_preds[name])
    if nan_mask.any():
        cal_preds[name][nan_mask] = cal_preds["pow2"][nan_mask]
    nan_mask = np.isnan(test_preds[name])
    if nan_mask.any():
        test_preds[name][nan_mask] = test_preds["pow2"][nan_mask]

# Stack: weighted average, grid search
best = (999, None, 0)
# Use Dirichlet-style: w_pow2, w_exp, w_log, w_lin
# Simplified: just try key combinations
combos = [
    ("pow2_only", {"pow2": 1.0}),
    ("pow2+lin", {"pow2": 0.5, "linear": 0.5}),
    ("pow2+exp+lin", {"pow2": 0.4, "exp_decay": 0.2, "linear": 0.4}),
    ("pow2+log+lin", {"pow2": 0.4, "log_power": 0.2, "linear": 0.4}),
    ("all4_equal", {"pow2": 0.25, "exp_decay": 0.25, "log_power": 0.25, "linear": 0.25}),
    ("pow2_heavy", {"pow2": 0.6, "exp_decay": 0.1, "log_power": 0.1, "linear": 0.2}),
]

# Also try systematic weight search for pow2 + linear + one other
for w_pow2 in np.arange(0.2, 0.8, 0.1):
    for w_lin in np.arange(0.1, 0.8 - w_pow2 + 0.05, 0.1):
        w_other = 1.0 - w_pow2 - w_lin
        if w_other < -0.01:
            continue
        w_other = max(w_other, 0)
        for other in ["exp_decay", "log_power"]:
            weights = {"pow2": w_pow2, other: w_other, "linear": w_lin}
            name = f"p{w_pow2:.1f}_l{w_lin:.1f}_{other[:3]}{w_other:.1f}"
            combos.append((name, weights))

for combo_name, weights in combos:
    pred = np.zeros(len(cal_targets), dtype=np.float32)
    for name, w in weights.items():
        pred += w * cal_preds[name]
    pred_t = torch.from_numpy(pred).to(DEVICE)
    for sigma in [0.018, 0.020, 0.022]:
        pmfs = truncnorm_pmf_batch(pred_t, torch.full_like(pred_t, sigma))
        med, mean, _ = compute_nll(pmfs, cal_targets_t)
        if med < best[0]:
            best = (med, weights, sigma)

print(f"Best on cal: NLL={best[0]:.3f}")
print(f"  weights: {best[1]}")
print(f"  sigma: {best[2]}")

# Apply best to test
weights, sigma = best[1], best[2]
pred_test = np.zeros(len(test_targets), dtype=np.float32)
for name, w in weights.items():
    pred_test += w * test_preds[name]
pred_test_t = torch.from_numpy(pred_test).to(DEVICE)
pmfs = truncnorm_pmf_batch(pred_test_t, torch.full_like(pred_test_t, sigma))
mt, nt, _ = compute_nll(pmfs, test_targets_t)
print(f"On test: NLL={mt:.3f} (mean={nt:.3f})")

# Compare with our current best (pow2+linear 0.5/0.5 sigma=0.020)
pred_curr = 0.5 * test_preds["pow2"] + 0.5 * test_preds["linear"]
pred_curr_t = torch.from_numpy(pred_curr).to(DEVICE)
pmfs = truncnorm_pmf_batch(pred_curr_t, torch.full_like(pred_curr_t, 0.020))
mt_curr, _, _ = compute_nll(pmfs, test_targets_t)
print(f"Current best (pow2+lin 0.5/0.5 s=0.020) on test: NLL={mt_curr:.3f}")

print(f"\nDone in {time.time() - t0:.1f}s")
