"""EXP-007: Neural network on curve features → (prediction, sigma)."""
import sys, io, time
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import curve_fit
from src.data import load_train, load_eval, get_observed, ANCHORS, N_BINS
from src.fast_knn import truncnorm_pmf_batch, compute_nll, DEVICE, BIN_EDGES_T
from src.submit import make_submission

t0 = time.time()


def pow2_func(x, a, b, c):
    return a * x ** (-b) + c


def extract_features(obs_idx, obs_vals, target_idx, lid):
    """Extract features from a curve. Returns feature vector or None."""
    x_obs = ANCHORS[obs_idx].astype(float)
    x_pred = float(ANCHORS[target_idx])

    # pow2 fit
    p0 = [1.0, 0.5, np.clip(obs_vals[-1], -0.09, 1.09)]
    try:
        popt, _ = curve_fit(pow2_func, x_obs, obs_vals,
                            p0=p0, bounds=([0, 0, -0.1], [100, 5, 1.1]), maxfev=5000)
        y_pow2 = np.clip(pow2_func(x_pred, *popt), 0.0, 1.0)
        residuals = obs_vals - pow2_func(x_obs, *popt)
        fit_rmse = np.sqrt(np.mean(residuals ** 2))
        pow2_a, pow2_b, pow2_c = popt
    except Exception:
        y_pow2 = obs_vals[-1]
        fit_rmse = 0.05
        pow2_a, pow2_b, pow2_c = 1.0, 0.5, obs_vals[-1]

    # Linear extrapolation
    n = min(10, len(obs_idx))
    xl = np.log(ANCHORS[obs_idx[-n:]].astype(float))
    yl = obs_vals[-n:]
    coeffs = np.polyfit(xl, yl, 1)
    y_lin = np.clip(np.polyval(coeffs, np.log(x_pred)), 0.0, 1.0)
    slope = coeffs[0]

    # Curve statistics
    n_obs = len(obs_idx)
    last_val = obs_vals[-1]
    first_val = obs_vals[0]
    val_range = first_val - last_val  # typically positive (error decreases)
    last_anchor = obs_idx[-1]
    target_anchor = target_idx

    # Recent trend (last 5 points)
    n5 = min(5, len(obs_vals))
    recent_slope = (obs_vals[-1] - obs_vals[-n5]) / n5 if n5 > 1 else 0
    recent_std = np.std(obs_vals[-n5:]) if n5 > 1 else 0

    # Residual stats (from pow2 fit)
    res_last5 = residuals[-5:] if len(residuals) >= 5 else residuals
    res_trend = np.mean(res_last5) if len(res_last5) > 0 else 0

    features = np.array([
        y_pow2,          # pow2 prediction
        y_lin,           # linear prediction
        pow2_a,          # pow2 param a
        pow2_b,          # pow2 param b
        pow2_c,          # pow2 param c (asymptote)
        fit_rmse,        # pow2 fit quality
        slope,           # log-linear slope
        n_obs,           # curve length
        last_val,        # last observed value
        first_val,       # first observed value
        val_range,       # first - last
        last_anchor,     # last observed anchor index
        recent_slope,    # slope of last 5 points
        recent_std,      # std of last 5 points
        res_trend,       # mean residual of last 5 points
        lid,             # learner identity
    ], dtype=np.float32)
    return features


class CurvePredictor(nn.Module):
    """Predicts (loc, log_sigma) from curve features."""
    def __init__(self, n_features=16, n_learners=12, emb_dim=4, hidden=64):
        super().__init__()
        self.learner_emb = nn.Embedding(n_learners, emb_dim)
        input_dim = n_features - 1 + emb_dim  # -1 for learner id replaced by embedding
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, 2),  # (loc_offset, log_sigma)
        )

    def forward(self, features, learner_ids):
        emb = self.learner_emb(learner_ids)
        # Remove learner id from features, concat embedding
        x = torch.cat([features[:, :-1], emb], dim=1)
        out = self.net(x)
        return out[:, 0], out[:, 1]  # loc_offset, log_sigma


def nll_loss(loc_offset, log_sigma, features, targets):
    """NLL loss using truncated normal."""
    # loc = pow2_pred + offset (features[:, 0] is pow2 pred)
    base_pred = 0.5 * features[:, 0] + 0.5 * features[:, 1]  # pow2+linear ensemble
    loc = base_pred + loc_offset
    sigma = torch.exp(log_sigma).clamp(min=0.005, max=0.2)

    # Compute NLL using truncated normal
    pmfs = truncnorm_pmf_batch(loc, sigma)
    bin_idx = (targets * N_BINS).long().clamp(0, N_BINS - 1)
    probs = pmfs[torch.arange(len(targets), device=DEVICE), bin_idx]
    return -torch.log(probs + 1e-10).mean()


# === Data setup ===
data, learner = load_train()
rng = np.random.default_rng(42)
split_idx = {s: [] for s in ["train", "cal", "test"]}
for lid in range(12):
    mask = np.where(learner == lid)[0]
    perm = rng.permutation(mask)
    n = len(perm)
    nt = int(n * 0.15)
    split_idx["test"].extend(perm[:nt])
    split_idx["cal"].extend(perm[nt:2 * nt])
    split_idx["train"].extend(perm[2 * nt:])
for k in split_idx:
    split_idx[k] = np.array(split_idx[k])

print(f"Splits: train={len(split_idx['train'])} cal={len(split_idx['cal'])} test={len(split_idx['test'])}")


def simulate_eval(curve):
    valid = np.where(~np.isnan(curve))[0]
    if len(valid) < 17:
        return None
    kept = valid[:-16]
    target_idx = kept[-1] + 16
    if target_idx >= 137 or np.isnan(curve[target_idx]):
        return None
    return kept, curve[kept], target_idx, curve[target_idx]


def build_dataset(indices):
    features_list, targets_list = [], []
    for i in indices:
        task = simulate_eval(data[i])
        if task is None:
            continue
        obs_idx, obs_vals, target_idx, target_val = task
        feat = extract_features(obs_idx, obs_vals, target_idx, learner[i])
        features_list.append(feat)
        targets_list.append(target_val)
    return np.array(features_list), np.array(targets_list, dtype=np.float32)


print("Building datasets...")
train_feat, train_targets = build_dataset(split_idx["train"])
cal_feat, cal_targets = build_dataset(split_idx["cal"])
test_feat, test_targets = build_dataset(split_idx["test"])
print(f"  train: {len(train_feat)}, cal: {len(cal_feat)}, test: {len(test_feat)}")

# Normalize features (except learner id which is last column)
feat_mean = train_feat[:, :-1].mean(axis=0)
feat_std = train_feat[:, :-1].std(axis=0) + 1e-8

def normalize(feat):
    feat = feat.copy()
    feat[:, :-1] = (feat[:, :-1] - feat_mean) / feat_std
    return feat

train_feat_n = normalize(train_feat)
cal_feat_n = normalize(cal_feat)
test_feat_n = normalize(test_feat)

# To tensors
train_feat_t = torch.from_numpy(train_feat_n).to(DEVICE)
train_targets_t = torch.from_numpy(train_targets).to(DEVICE)
train_lids_t = torch.from_numpy(train_feat[:, -1].astype(np.int64)).to(DEVICE)
train_feat_raw_t = torch.from_numpy(train_feat).to(DEVICE)

cal_feat_t = torch.from_numpy(cal_feat_n).to(DEVICE)
cal_targets_t = torch.from_numpy(cal_targets).to(DEVICE)
cal_lids_t = torch.from_numpy(cal_feat[:, -1].astype(np.int64)).to(DEVICE)
cal_feat_raw_t = torch.from_numpy(cal_feat).to(DEVICE)

test_feat_t = torch.from_numpy(test_feat_n).to(DEVICE)
test_targets_t = torch.from_numpy(test_targets).to(DEVICE)
test_lids_t = torch.from_numpy(test_feat[:, -1].astype(np.int64)).to(DEVICE)
test_feat_raw_t = torch.from_numpy(test_feat).to(DEVICE)

# === Train ===
print("\nTraining neural network...")
model = CurvePredictor(n_features=16, hidden=64).to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=200)

batch_size = 1024
n_train = len(train_feat_t)
best_cal_nll = 999
patience = 20
patience_counter = 0

for epoch in range(200):
    model.train()
    perm = torch.randperm(n_train, device=DEVICE)
    epoch_loss = 0
    n_batches = 0
    for start in range(0, n_train, batch_size):
        idx = perm[start:start + batch_size]
        loc_off, log_sig = model(train_feat_t[idx], train_lids_t[idx])
        loss = nll_loss(loc_off, log_sig, train_feat_raw_t[idx], train_targets_t[idx])
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        epoch_loss += loss.item()
        n_batches += 1
    scheduler.step()

    # Evaluate on cal
    model.eval()
    with torch.no_grad():
        loc_off, log_sig = model(cal_feat_t, cal_lids_t)
        base_pred = 0.5 * cal_feat_raw_t[:, 0] + 0.5 * cal_feat_raw_t[:, 1]
        loc = base_pred + loc_off
        sigma = torch.exp(log_sig).clamp(min=0.005, max=0.2)
        pmfs = truncnorm_pmf_batch(loc, sigma)
        cal_nll, cal_mean_nll, _ = compute_nll(pmfs, cal_targets_t)

    if epoch % 20 == 0 or cal_nll < best_cal_nll:
        print(f"  epoch {epoch:3d}: train_loss={epoch_loss/n_batches:.3f}  "
              f"cal_median_NLL={cal_nll:.3f}  cal_mean_NLL={cal_mean_nll:.3f}  "
              f"sigma=[{sigma.min().item():.4f}, {sigma.median().item():.4f}, {sigma.max().item():.4f}]")

    if cal_nll < best_cal_nll:
        best_cal_nll = cal_nll
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
        patience_counter = 0
    else:
        patience_counter += 1
        if patience_counter >= patience:
            print(f"  Early stopping at epoch {epoch}")
            break

# === Evaluate best model on test ===
model.load_state_dict(best_state)
model.eval()
with torch.no_grad():
    loc_off, log_sig = model(test_feat_t, test_lids_t)
    base_pred = 0.5 * test_feat_raw_t[:, 0] + 0.5 * test_feat_raw_t[:, 1]
    loc = base_pred + loc_off
    sigma = torch.exp(log_sig).clamp(min=0.005, max=0.2)
    pmfs = truncnorm_pmf_batch(loc, sigma)
    test_nll, test_mean_nll, _ = compute_nll(pmfs, test_targets_t)

print(f"\n=== RESULTS ===")
print(f"Best cal NLL: {best_cal_nll:.3f}")
print(f"Test NLL: {test_nll:.3f} (mean={test_mean_nll:.3f})")

# Compare: baseline ensemble
base_test = 0.5 * test_feat_raw_t[:, 0] + 0.5 * test_feat_raw_t[:, 1]
for s in [0.018, 0.020]:
    pmfs_base = truncnorm_pmf_batch(base_test, torch.full_like(base_test, s))
    mt, nt, _ = compute_nll(pmfs_base, test_targets_t)
    print(f"Baseline (pow2+lin, sigma={s}): test NLL={mt:.3f} (mean={nt:.3f})")

# Point prediction comparison
errors_nn = torch.abs(loc - test_targets_t)
errors_base = torch.abs(base_test - test_targets_t)
print(f"\nPoint MAE: NN={errors_nn.mean().item():.4f}, baseline={errors_base.mean().item():.4f}")
print(f"Learned sigma: min={sigma.min().item():.4f}, median={sigma.median().item():.4f}, max={sigma.max().item():.4f}")

# Save model
torch.save({"state_dict": best_state, "feat_mean": feat_mean, "feat_std": feat_std},
           "experiments/exp007_model.pt")
print(f"\nDone in {time.time() - t0:.1f}s")
