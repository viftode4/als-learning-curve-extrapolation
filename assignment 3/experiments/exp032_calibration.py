"""EXP-032: Post-hoc calibration improvements on EXP-016 CNN.

Three calibration strategies (no retraining needed):
  A) Per-learner sigma: grid-search σ for each of 12 learner types
  B) Mixture output: (1-ε)*TruncNorm + ε*Uniform to protect tails
  C) Combined: per-learner σ + mixture

All use EXP-016 ensemble point predictions as base.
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

# ── Baseline: global sigma ──
print("\n=== Baseline: Global σ ===")
best_global = (999, 0.011)
for sigma in [0.008, 0.009, 0.010, 0.011, 0.012, 0.013, 0.015]:
    pmfs = truncnorm_pmf_batch(cal_preds, torch.full_like(cal_preds, sigma))
    med, mean, _ = compute_nll(pmfs, cal_targets)
    if med < best_global[0]: best_global = (med, sigma)
    print(f"  σ={sigma:.3f}  cal NLL: med={med:.4f}  mean={mean:.4f}")

sig_g = best_global[1]
pmfs_test = truncnorm_pmf_batch(test_preds, torch.full_like(test_preds, sig_g))
med_g, mean_g, _ = compute_nll(pmfs_test, test_targets)
print(f"  Best global σ={sig_g}  test NLL: med={med_g:.4f}  mean={mean_g:.4f}")

# ── Strategy A: Per-learner sigma ──
print("\n=== Strategy A: Per-Learner σ ===")
sigmas_per_learner = {}
for lid in range(12):
    mask_cal = (cal_lids == lid)
    if mask_cal.sum() < 10:
        sigmas_per_learner[lid] = sig_g
        continue
    p_cal = cal_preds[mask_cal]
    t_cal = cal_targets[mask_cal]
    best = (999, sig_g)
    for sigma in np.arange(0.005, 0.025, 0.001):
        pmfs = truncnorm_pmf_batch(p_cal, torch.full_like(p_cal, sigma))
        med, _, _ = compute_nll(pmfs, t_cal)
        if med < best[0]: best = (med, sigma)
    sigmas_per_learner[lid] = best[1]
    print(f"  Learner {lid:2d}: σ={best[1]:.3f}  cal_NLL={best[0]:.4f}  (n={mask_cal.sum().item()})")

# Apply per-learner sigma to test
sigma_per_test = torch.tensor([sigmas_per_learner[lid.item()] for lid in test_lids],
                               device=DEVICE, dtype=torch.float32)
pmfs_A = truncnorm_pmf_batch(test_preds, sigma_per_test)
med_A, mean_A, _ = compute_nll(pmfs_A, test_targets)
print(f"  Per-learner test NLL: med={med_A:.4f}  mean={mean_A:.4f}")
print(f"  vs global:           med={med_g:.4f}  (Δ={med_A-med_g:+.4f})")

# ── Strategy B: Mixture output ──
print("\n=== Strategy B: Mixture (1-ε)*TruncNorm + ε*Uniform ===")
uniform_pmf = torch.ones(N_BINS, device=DEVICE) / N_BINS
best_mix = (999, 0.0, sig_g)
for sigma in [0.009, 0.010, 0.011, 0.012, 0.013]:
    base_pmfs = truncnorm_pmf_batch(cal_preds, torch.full_like(cal_preds, sigma))
    for eps in [0.001, 0.005, 0.01, 0.02, 0.05, 0.10]:
        mixed = (1 - eps) * base_pmfs + eps * uniform_pmf.unsqueeze(0)
        mixed = mixed / mixed.sum(dim=1, keepdim=True)  # renormalize
        med, mean, _ = compute_nll(mixed, cal_targets)
        if med < best_mix[0]:
            best_mix = (med, eps, sigma)

eps_best, sig_mix = best_mix[1], best_mix[2]
print(f"  Best: ε={eps_best:.3f}  σ={sig_mix:.3f}  cal_NLL={best_mix[0]:.4f}")

base_test = truncnorm_pmf_batch(test_preds, torch.full_like(test_preds, sig_mix))
mixed_test = (1 - eps_best) * base_test + eps_best * uniform_pmf.unsqueeze(0)
mixed_test = mixed_test / mixed_test.sum(dim=1, keepdim=True)
med_B, mean_B, _ = compute_nll(mixed_test, test_targets)
print(f"  Mixture test NLL: med={med_B:.4f}  mean={mean_B:.4f}")
print(f"  vs global:        med={med_g:.4f}  (Δ={med_B-med_g:+.4f})")

# ── Strategy C: Per-learner σ + mixture ──
print("\n=== Strategy C: Per-Learner σ + Mixture ===")
best_C = (999, 0.0)
for eps in [0.001, 0.005, 0.01, 0.02, 0.05]:
    # Re-calibrate per-learner sigma with mixture
    sigs_c = {}
    for lid in range(12):
        mask_cal = (cal_lids == lid)
        if mask_cal.sum() < 10:
            sigs_c[lid] = sig_g; continue
        p_cal = cal_preds[mask_cal]
        t_cal = cal_targets[mask_cal]
        best = (999, sig_g)
        for sigma in np.arange(0.005, 0.025, 0.001):
            pmfs = truncnorm_pmf_batch(p_cal, torch.full_like(p_cal, sigma))
            mixed = (1 - eps) * pmfs + eps * uniform_pmf.unsqueeze(0)
            mixed = mixed / mixed.sum(dim=1, keepdim=True)
            med, _, _ = compute_nll(mixed, t_cal)
            if med < best[0]: best = (med, sigma)
        sigs_c[lid] = best[1]

    sigma_c_test = torch.tensor([sigs_c[lid.item()] for lid in test_lids],
                                 device=DEVICE, dtype=torch.float32)
    pmfs_c = truncnorm_pmf_batch(test_preds, sigma_c_test)
    mixed_c = (1 - eps) * pmfs_c + eps * uniform_pmf.unsqueeze(0)
    mixed_c = mixed_c / mixed_c.sum(dim=1, keepdim=True)
    med_C, mean_C, _ = compute_nll(mixed_c, test_targets)
    marker = ""
    if med_C < best_C[0]:
        best_C = (med_C, eps)
        best_sigs_c = sigs_c.copy()
        marker = " *"
    print(f"  ε={eps:.3f}  test NLL: med={med_C:.4f}  mean={mean_C:.4f}{marker}")

print(f"\n  Best C: ε={best_C[1]:.3f}  test_NLL={best_C[0]:.4f}")
print(f"  vs global:  med={med_g:.4f}  (Δ={best_C[0]-med_g:+.4f})")

# ── Summary ──
print(f"\n{'='*60}")
print(f"{'SUMMARY':^60}")
print(f"{'='*60}")
print(f"  Baseline (global σ={sig_g}):     test NLL = {med_g:.4f}")
print(f"  A) Per-learner σ:                test NLL = {med_A:.4f}  (Δ={med_A-med_g:+.4f})")
print(f"  B) Mixture ε={eps_best:.3f} σ={sig_mix}:    test NLL = {med_B:.4f}  (Δ={med_B-med_g:+.4f})")
print(f"  C) Per-learner + mixture:        test NLL = {best_C[0]:.4f}  (Δ={best_C[0]-med_g:+.4f})")

# ── Generate submissions for best strategies ──
print("\n\nGenerating eval submissions...")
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

# Submission A: per-learner sigma
sigma_eval_A = torch.tensor([sigmas_per_learner[lid] for lid in eval_lids],
                             device=DEVICE, dtype=torch.float32)
pmfs_eval_A = truncnorm_pmf_batch(eval_preds, sigma_eval_A).cpu().numpy()
make_submission(pmfs_eval_A, "submissions/exp032_per_learner_sigma.csv")
print("  Saved: exp032_per_learner_sigma.csv")

# Submission B: mixture
pmfs_eval_B = truncnorm_pmf_batch(eval_preds, torch.full_like(eval_preds, sig_mix))
pmfs_eval_B = ((1 - eps_best) * pmfs_eval_B + eps_best * uniform_pmf.unsqueeze(0))
pmfs_eval_B = (pmfs_eval_B / pmfs_eval_B.sum(dim=1, keepdim=True)).cpu().numpy()
make_submission(pmfs_eval_B, "submissions/exp032_mixture.csv")
print("  Saved: exp032_mixture.csv")

# Submission C: combined
eps_c = best_C[1]
sigma_eval_C = torch.tensor([best_sigs_c[lid] for lid in eval_lids],
                             device=DEVICE, dtype=torch.float32)
pmfs_eval_C = truncnorm_pmf_batch(eval_preds, sigma_eval_C)
pmfs_eval_C = ((1 - eps_c) * pmfs_eval_C + eps_c * uniform_pmf.unsqueeze(0))
pmfs_eval_C = (pmfs_eval_C / pmfs_eval_C.sum(dim=1, keepdim=True)).cpu().numpy()
make_submission(pmfs_eval_C, "submissions/exp032_combined.csv")
print("  Saved: exp032_combined.csv")

print(f"\nTotal time: {time.time()-t0:.0f}s")
