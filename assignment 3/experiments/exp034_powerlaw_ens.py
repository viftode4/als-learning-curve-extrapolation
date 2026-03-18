"""EXP-034: Power-law + CNN geometric mean ensemble.

Fit power-law a*x^(-b)+c per curve, get point prediction at target anchor.
Combine with CNN via geometric mean on PMFs:
  log_pmf = α*log(CNN_pmf) + (1-α)*log(PL_pmf)
  pmf = softmax(log_pmf)

Power-law adds a complementary inductive bias (parametric global shape)
vs CNN (local extrapolation from recent values).
"""
import sys, time, warnings
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
warnings.filterwarnings("ignore", category=RuntimeWarning)

import numpy as np
from scipy.optimize import curve_fit
import torch
import torch.nn as nn
from src.data import load_train, load_eval, get_observed, ANCHORS, N_BINS
from src.fast_knn import truncnorm_pmf_batch, compute_nll, DEVICE
from src.submit import make_submission

t0 = time.time()
SEQ_LEN   = 50
ANCHORS_f = ANCHORS.astype(np.float32)

# ── Power-law fitting ──
def power_law(x, a, b, c):
    return a * np.power(x, -b) + c

def fit_power_law(x_vals, y_vals, n_restarts=50):
    """Fit power-law with multiple restarts. Returns (a, b, c) or None."""
    best_params = None
    best_resid = np.inf
    rng = np.random.default_rng(42)

    for _ in range(n_restarts):
        try:
            a0 = rng.uniform(0.01, 2.0)
            b0 = rng.uniform(0.01, 2.0)
            c0 = rng.uniform(0, max(0.01, y_vals[-1]))
            popt, _ = curve_fit(power_law, x_vals, y_vals, p0=[a0, b0, c0],
                                maxfev=2000, bounds=([0, 0, 0], [10, 5, 1]))
            pred = power_law(x_vals, *popt)
            resid = np.mean((pred - y_vals)**2)
            if resid < best_resid and np.all(np.isfinite(popt)):
                best_resid = resid
                best_params = popt
        except (RuntimeError, ValueError, OverflowError):
            continue
    return best_params

def predict_power_law(x_obs, y_obs, x_target):
    """Predict y at x_target using fitted power-law. Returns prediction or None."""
    if len(x_obs) < 3:
        return None
    params = fit_power_law(x_obs.astype(np.float64), y_obs.astype(np.float64))
    if params is None:
        return None
    pred = power_law(x_target, *params)
    if not np.isfinite(pred) or pred < 0 or pred > 1:
        return None
    return float(pred)


# ── EXP-016 CNN ──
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

print("Loading EXP-016 models...")
ckpt = torch.load("experiments/exp016_ensemble.pt", map_location=DEVICE, weights_only=False)
models = []
for state in ckpt["states"]:
    m = CurveNet016().to(DEVICE); m.load_state_dict(state); m.eval()
    models.append(m)
print(f"  {len(models)} models")

# ── Data ──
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
print(f"Cal: {len(cal_tasks)}, Test: {len(test_tasks)}")

# ── CNN predictions ──
def predict_cnn(tasks):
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

print("\nCNN predictions...")
cnn_cal = predict_cnn(cal_tasks)
cnn_test = predict_cnn(test_tasks)

# ── Power-law predictions ──
print("Power-law predictions (cal)...")
pl_cal_list = []
pl_valid_cal = []
for i, (ci, kept, kv, ti, tgt, lid) in enumerate(cal_tasks):
    x_obs = ANCHORS_f[kept] + 1.0  # +1 to avoid x=0
    y_obs = kv
    x_target = float(ANCHORS_f[ti]) + 1.0
    pred = predict_power_law(x_obs, y_obs, x_target)
    if pred is not None:
        pl_cal_list.append(pred)
        pl_valid_cal.append(i)
    if (i + 1) % 1000 == 0:
        print(f"  {i+1}/{len(cal_tasks)}  ({len(pl_valid_cal)} valid)")

print(f"  Power-law valid: {len(pl_valid_cal)}/{len(cal_tasks)} ({100*len(pl_valid_cal)/len(cal_tasks):.0f}%)")

print("Power-law predictions (test)...")
pl_test_list = []
pl_valid_test = []
for i, (ci, kept, kv, ti, tgt, lid) in enumerate(test_tasks):
    x_obs = ANCHORS_f[kept] + 1.0
    y_obs = kv
    x_target = float(ANCHORS_f[ti]) + 1.0
    pred = predict_power_law(x_obs, y_obs, x_target)
    if pred is not None:
        pl_test_list.append(pred)
        pl_valid_test.append(i)
    if (i + 1) % 1000 == 0:
        print(f"  {i+1}/{len(test_tasks)}  ({len(pl_valid_test)} valid)")

print(f"  Power-law valid: {len(pl_valid_test)}/{len(test_tasks)} ({100*len(pl_valid_test)/len(test_tasks):.0f}%)")

# ── Power-law standalone quality ──
pl_test_preds = torch.tensor(pl_test_list, device=DEVICE)
pl_test_tgts = torch.tensor([test_tasks[i][4] for i in pl_valid_test], device=DEVICE)
pl_mae = (pl_test_preds - pl_test_tgts).abs().mean().item()
print(f"\nPower-law MAE (valid only): {pl_mae:.5f}")

best_pl_nll = 999
for sigma in [0.010, 0.015, 0.020, 0.025, 0.030, 0.040, 0.050]:
    pmfs = truncnorm_pmf_batch(pl_test_preds, torch.full_like(pl_test_preds, sigma))
    med, _, _ = compute_nll(pmfs, pl_test_tgts)
    if med < best_pl_nll: best_pl_nll = med; best_pl_sig = sigma
    print(f"  σ={sigma:.3f}  PL test NLL: med={med:.4f}")

print(f"  Best PL: σ={best_pl_sig}  NLL={best_pl_nll:.4f}")

# ── Geometric mean ensemble (on valid subset) ──
print("\n=== Geometric Mean Ensemble ===")
# Only use samples where PL fit succeeded
cnn_cal_valid = cnn_cal[pl_valid_cal]
cal_tgt_valid = torch.tensor([cal_tasks[i][4] for i in pl_valid_cal], device=DEVICE)
pl_cal_preds = torch.tensor(pl_cal_list, device=DEVICE)

cnn_test_valid = cnn_test[pl_valid_test]

# For invalid PL predictions, fall back to CNN only
print("\nSweeping α (CNN weight) and σ:")
best_ens = (999, 1.0, 0.011)
for alpha in [0.80, 0.85, 0.90, 0.95, 0.98, 1.0]:
    # Blend point predictions (weighted average)
    blend_cal = alpha * cnn_cal_valid + (1 - alpha) * pl_cal_preds
    blend_test = alpha * cnn_test_valid + (1 - alpha) * pl_test_preds
    for sigma in [0.010, 0.011, 0.012, 0.013, 0.015]:
        pmfs_c = truncnorm_pmf_batch(blend_cal, torch.full_like(blend_cal, sigma))
        med_c, _, _ = compute_nll(pmfs_c, cal_tgt_valid)
        if med_c < best_ens[0]:
            best_ens = (med_c, alpha, sigma)
    # Show best sigma for this alpha
    blend_test_a = alpha * cnn_test_valid + (1 - alpha) * pl_test_preds
    pmfs_t = truncnorm_pmf_batch(blend_test_a, torch.full_like(blend_test_a, best_ens[2]))
    med_t, _, _ = compute_nll(pmfs_t, pl_test_tgts)
    print(f"  α={alpha:.2f}  best_σ={best_ens[2]:.3f}  cal={best_ens[0]:.4f}  test(valid)={med_t:.4f}")

alpha_best, sig_ens = best_ens[1], best_ens[2]
print(f"\nBest: α={alpha_best:.2f}  σ={sig_ens}")

# Also try geometric mean on PMF level
print("\n=== Geometric Mean on PMF level ===")
best_geo = (999, 1.0, 0.011, 0.011)
for alpha in [0.85, 0.90, 0.95]:
    for sig_cnn in [0.010, 0.011, 0.012]:
        for sig_pl in [0.015, 0.020, 0.025, 0.030]:
            pmf_cnn = truncnorm_pmf_batch(cnn_cal_valid, torch.full_like(cnn_cal_valid, sig_cnn))
            pmf_pl  = truncnorm_pmf_batch(pl_cal_preds, torch.full_like(pl_cal_preds, sig_pl))
            log_blend = alpha * torch.log(pmf_cnn + 1e-12) + (1 - alpha) * torch.log(pmf_pl + 1e-12)
            blend_pmf = torch.softmax(log_blend, dim=1)
            med, _, _ = compute_nll(blend_pmf, cal_tgt_valid)
            if med < best_geo[0]:
                best_geo = (med, alpha, sig_cnn, sig_pl)

a_g, sc_g, sp_g = best_geo[1], best_geo[2], best_geo[3]
print(f"  Best geo: α={a_g}  σ_cnn={sc_g}  σ_pl={sp_g}  cal_NLL={best_geo[0]:.4f}")

# Test
pmf_cnn_t = truncnorm_pmf_batch(cnn_test_valid, torch.full_like(cnn_test_valid, sc_g))
pmf_pl_t  = truncnorm_pmf_batch(pl_test_preds, torch.full_like(pl_test_preds, sp_g))
log_blend_t = a_g * torch.log(pmf_cnn_t + 1e-12) + (1 - a_g) * torch.log(pmf_pl_t + 1e-12)
blend_pmf_t = torch.softmax(log_blend_t, dim=1)
med_geo, mean_geo, _ = compute_nll(blend_pmf_t, pl_test_tgts)
print(f"  Geo-mean test NLL (valid subset): med={med_geo:.4f}")

# Full test NLL (fallback CNN-only for invalid PL)
print("\n=== Full test NLL (with CNN fallback) ===")
cnn_full_pmf = truncnorm_pmf_batch(cnn_test, torch.full_like(cnn_test, 0.011))
full_pmf = cnn_full_pmf.clone()  # start with CNN
# Override valid indices with blend
pmf_blend_valid = blend_pmf_t
for j, idx in enumerate(pl_valid_test):
    full_pmf[idx] = pmf_blend_valid[j]
full_pmf = full_pmf / full_pmf.sum(dim=1, keepdim=True)
test_targets = torch.tensor([t[4] for t in test_tasks], device=DEVICE)
med_full, mean_full, _ = compute_nll(full_pmf, test_targets)
print(f"  Full test NLL: med={med_full:.4f}  mean={mean_full:.4f}")
print(f"  CNN-only:      med=3.8139")

# ── Generate submission ──
print("\nGenerating eval submissions...")
eval_data, eval_learner = load_eval()

# CNN eval predictions
eval_seqs, eval_metas, eval_lvs = [], [], []
for i, curve in enumerate(eval_data):
    obs_idx, obs_vals = get_observed(curve)
    lid = int(eval_learner[i]); vals = obs_vals.astype(np.float32); n = len(vals)
    raw = vals[-SEQ_LEN:] if n >= SEQ_LEN else np.concatenate([np.full(SEQ_LEN-n, vals[0], np.float32), vals])
    eval_seqs.append(raw)
    eval_metas.append([lid, min(n,50)/50.0, float(ANCHORS_f[obs_idx[-1]])/10000.0])
    eval_lvs.append(float(raw[-1]))
eval_seqs_t = torch.from_numpy(np.stack(eval_seqs)).to(DEVICE)
eval_meta_t = torch.from_numpy(np.array(eval_metas, np.float32)).to(DEVICE)
eval_lid_t = eval_meta_t[:,0].long()
eval_lv_t = torch.tensor(eval_lvs, dtype=torch.float32, device=DEVICE)
with torch.no_grad():
    eval_delta = torch.stack([m(eval_seqs_t, eval_lid_t, eval_meta_t) for m in models]).mean(0)
eval_cnn_pred = (eval_lv_t + eval_delta).clamp(0, 1)

# Power-law eval predictions
print("Power-law on eval set...")
eval_cnn_pmf = truncnorm_pmf_batch(eval_cnn_pred, torch.full_like(eval_cnn_pred, sc_g))
eval_pmf = eval_cnn_pmf.clone()

n_pl_valid = 0
for i, curve in enumerate(eval_data):
    obs_idx, obs_vals = get_observed(curve)
    if len(obs_idx) < 4: continue
    x_obs = ANCHORS_f[obs_idx] + 1.0
    y_obs = obs_vals.astype(np.float32)
    tgt_idx = min(obs_idx[-1] + 16, len(ANCHORS) - 1)
    x_target = float(ANCHORS_f[tgt_idx]) + 1.0
    pred = predict_power_law(x_obs, y_obs, x_target)
    if pred is None: continue
    n_pl_valid += 1
    pl_pred_t = torch.tensor([pred], device=DEVICE)
    pmf_pl = truncnorm_pmf_batch(pl_pred_t, torch.tensor([sp_g], device=DEVICE))
    cnn_pmf_i = eval_cnn_pmf[i:i+1]
    log_blend = a_g * torch.log(cnn_pmf_i + 1e-12) + (1 - a_g) * torch.log(pmf_pl + 1e-12)
    eval_pmf[i] = torch.softmax(log_blend, dim=1).squeeze(0)

eval_pmf = eval_pmf / eval_pmf.sum(dim=1, keepdim=True)
print(f"  PL valid: {n_pl_valid}/{len(eval_data)}")
make_submission(eval_pmf.cpu().numpy(), "submissions/exp034_powerlaw_ens.csv")

print(f"\nTotal time: {time.time()-t0:.0f}s")
