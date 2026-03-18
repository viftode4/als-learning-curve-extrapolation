"""EXP-052: Adaptive distribution — Gaussian for confident, heavier for uncertain.

Use ensemble disagreement to decide per-instance distribution.
Low std → sharp Gaussian. High std → wider or mixture.
"""
import sys, time
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import torch
from src.data import load_train, ANCHORS, N_BINS
from src.fast_knn import truncnorm_pmf_batch, compute_nll, DEVICE

t0 = time.time()
SEQ_LEN = 50; ANCHORS_f = ANCHORS.astype(np.float32)
BIN_EDGES_T = torch.linspace(0, 1, N_BINS + 1, device=DEVICE)
data, learner = load_train()

rng = np.random.default_rng(42)
train_idx, cal_idx, test_idx = [], [], []
for lid in range(12):
    mask = np.where(learner == lid)[0]; perm = rng.permutation(mask)
    n = len(perm); nt = int(n * 0.15)
    test_idx.extend(perm[:nt]); cal_idx.extend(perm[nt:2*nt]); train_idx.extend(perm[2*nt:])
train_idx, cal_idx, test_idx = map(np.array, [train_idx, cal_idx, test_idx])

def build_examples(curve_indices):
    seqs, lids, n_obs_a, last_anc_a, last_vals, targets_delta = [], [], [], [], [], []
    for ci in curve_indices:
        curve = data[ci]; valid = np.where(~np.isnan(curve))[0]
        if len(valid) < 17: continue
        lid = int(learner[ci]); vals = curve[valid].astype(np.float32)
        ep = len(valid)-16; kept = valid[:ep]; ti = kept[-1]+16
        if ti >= 137 or np.isnan(curve[ti]): continue
        n = ep; raw = vals[max(0,n-SEQ_LEN):n]
        if len(raw) < SEQ_LEN:
            raw = np.concatenate([np.full(SEQ_LEN-len(raw), raw[0], np.float32), raw])
        last_val = float(raw[-1]); delta = float(curve[ti]) - last_val
        seqs.append(raw); lids.append(lid); n_obs_a.append(min(n,50)/50.0)
        last_anc_a.append(float(ANCHORS_f[kept[-1]])/10000.0)
        last_vals.append(last_val); targets_delta.append(delta)
    return (np.stack(seqs).astype(np.float32),
            np.column_stack([lids, n_obs_a, last_anc_a]).astype(np.float32),
            np.array(last_vals, np.float32), np.array(targets_delta, np.float32))

# ── Load models ───────────────────────────────────────────────────────────
from experiments.exp051_heavy_tail_pmf import ResBlock, CurveNet

print("Loading exp037 ensemble...")
ckpt = torch.load("experiments/exp037_ensemble.pt", map_location=DEVICE)
models = []
for state in ckpt["states"]:
    m = CurveNet().to(DEVICE); m.load_state_dict(state); m.eval()
    models.append(m)
print(f"  Loaded {len(models)} models")

ca_s, ca_m, ca_lv, ca_td = build_examples(cal_idx)
te_s, te_m, te_lv, te_td = build_examples(test_idx)
print(f"  Cal={len(ca_td)}, Test={len(te_td)}")

def to_gpu(*a): return [torch.from_numpy(x).to(DEVICE) for x in a]
ca_s_g, ca_m_g, ca_lv_g = to_gpu(ca_s, ca_m, ca_lv); ca_l_g = ca_m_g[:,0].long()
ca_yt_g = ca_lv_g + torch.from_numpy(ca_td).to(DEVICE)
te_s_g, te_m_g, te_lv_g = to_gpu(te_s, te_m, te_lv); te_l_g = te_m_g[:,0].long()
te_yt_g = te_lv_g + torch.from_numpy(te_td).to(DEVICE)

# ── Get per-model predictions and ensemble stats ─────────────────────────
with torch.no_grad():
    ca_preds = torch.stack([m(ca_s_g, ca_l_g, ca_m_g) for m in models])  # (10, N)
    te_preds = torch.stack([m(te_s_g, te_l_g, te_m_g) for m in models])
    ca_mu = ca_lv_g + ca_preds.mean(0)
    te_mu = te_lv_g + te_preds.mean(0)
    ca_std = ca_preds.std(0)  # ensemble disagreement
    te_std = te_preds.std(0)

print(f"\nEnsemble std stats:")
print(f"  Cal: mean={ca_std.mean():.4f}, median={ca_std.median():.4f}, "
      f"p90={ca_std.quantile(0.9):.4f}, max={ca_std.max():.4f}")

# ── PMF helpers ───────────────────────────────────────────────────────────
def gauss_pmf(locs, scales):
    edges = BIN_EDGES_T.unsqueeze(0)
    z = (edges - locs.unsqueeze(1)) / scales.unsqueeze(1)
    cdf = 0.5 * (1 + torch.erf(z / 1.4142135623730951))
    cdf_0 = cdf[:, 0:1]; cdf_1 = cdf[:, -1:]
    cdf = (cdf - cdf_0) / (cdf_1 - cdf_0 + 1e-10)
    pmf = torch.diff(cdf, dim=1).clamp(min=1e-10)
    return pmf / pmf.sum(dim=1, keepdim=True)

def laplace_pmf(locs, scales):
    edges = BIN_EDGES_T.unsqueeze(0)
    x = (edges - locs.unsqueeze(1)) / scales.unsqueeze(1)
    cdf = 0.5 + 0.5 * torch.sign(x) * (1 - torch.exp(-torch.abs(x)))
    cdf_0 = cdf[:, 0:1]; cdf_1 = cdf[:, -1:]
    cdf = (cdf - cdf_0) / (cdf_1 - cdf_0 + 1e-10)
    pmf = torch.diff(cdf, dim=1).clamp(min=1e-10)
    return pmf / pmf.sum(dim=1, keepdim=True)

# ── Baseline ─────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print("BASELINE: Global Gaussian σ=0.011")
pmfs = gauss_pmf(te_mu, torch.full_like(te_mu, 0.011))
base_nll, base_mn, _ = compute_nll(pmfs, te_yt_g)
print(f"  Test: median={base_nll:.3f}, mean={base_mn:.3f}")

# ══════════════════════════════════════════════════════════════════════════
# APPROACH 1: Per-instance sigma = f(ensemble_std)
# ══════════════════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print("1. Per-instance Gaussian sigma = base + scale * ensemble_std")
print(f"{'='*60}")
best_nll = 999; best_params = None
for base_int in range(5, 16):
    base = base_int / 1000.0
    for scale_int in range(0, 80, 2):
        scale = scale_int / 100.0
        sig = (base + scale * ca_std).clamp(min=0.003, max=0.10)
        pmfs = gauss_pmf(ca_mu, sig)
        nll, _, _ = compute_nll(pmfs, ca_yt_g)
        if nll < best_nll: best_nll = nll; best_params = (base, scale)
b, s = best_params
print(f"  Best: base={b:.3f}, scale={s:.2f}, cal NLL={best_nll:.3f}")
te_sig = (b + s * te_std).clamp(min=0.003, max=0.10)
pmfs = gauss_pmf(te_mu, te_sig)
nll1, mn1, _ = compute_nll(pmfs, te_yt_g)
print(f"  Test: median={nll1:.3f} ({nll1-base_nll:+.3f}), mean={mn1:.3f}")

# ══════════════════════════════════════════════════════════════════════════
# APPROACH 2: Geometric mean of Gaussian PMFs at different sigmas
# ══════════════════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print("2. Geometric mean of two Gaussian PMFs (sharp + wide)")
print(f"{'='*60}")
best_nll = 999; best_params = None
for s1_int in range(7, 14):
    s1 = s1_int / 1000.0
    for s2_int in range(15, 60, 3):
        s2 = s2_int / 1000.0
        for alpha_int in range(80, 100, 2):
            alpha = alpha_int / 100.0
            pmf1 = gauss_pmf(ca_mu, torch.full_like(ca_mu, s1))
            pmf2 = gauss_pmf(ca_mu, torch.full_like(ca_mu, s2))
            # Geometric mean: pmf = pmf1^α * pmf2^(1-α), normalized
            log_pmf = alpha * torch.log(pmf1) + (1 - alpha) * torch.log(pmf2)
            pmf = torch.exp(log_pmf)
            pmf = pmf / pmf.sum(dim=1, keepdim=True)
            nll, _, _ = compute_nll(pmf, ca_yt_g)
            if nll < best_nll: best_nll = nll; best_params = (s1, s2, alpha)
s1, s2, alpha = best_params
print(f"  Best: σ1={s1:.3f}, σ2={s2:.3f}, α={alpha:.2f}, cal NLL={best_nll:.3f}")
pmf1 = gauss_pmf(te_mu, torch.full_like(te_mu, s1))
pmf2 = gauss_pmf(te_mu, torch.full_like(te_mu, s2))
log_pmf = alpha * torch.log(pmf1) + (1 - alpha) * torch.log(pmf2)
pmf = torch.exp(log_pmf); pmf = pmf / pmf.sum(dim=1, keepdim=True)
nll2, mn2, _ = compute_nll(pmf, te_yt_g)
print(f"  Test: median={nll2:.3f} ({nll2-base_nll:+.3f}), mean={mn2:.3f}")

# ══════════════════════════════════════════════════════════════════════════
# APPROACH 3: Adaptive — Gaussian for confident, mixture for uncertain
# Split at various percentiles of ensemble_std
# ══════════════════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print("3. Adaptive: sharp Gaussian if confident, wider if uncertain")
print(f"{'='*60}")
best_nll = 999; best_params = None
for pct in [50, 60, 70, 80, 90]:
    threshold = ca_std.quantile(pct / 100.0).item()
    confident = ca_std <= threshold
    for s_conf_int in range(7, 14):
        s_conf = s_conf_int / 1000.0
        for s_unconf_int in range(12, 35, 2):
            s_unconf = s_unconf_int / 1000.0
            if s_unconf <= s_conf: continue
            sig = torch.where(confident, s_conf, s_unconf)
            pmfs = gauss_pmf(ca_mu, sig)
            nll, _, _ = compute_nll(pmfs, ca_yt_g)
            if nll < best_nll: best_nll = nll; best_params = (pct, s_conf, s_unconf, threshold)
pct, s_conf, s_unconf, threshold = best_params
print(f"  Best: pct={pct}, σ_conf={s_conf:.3f}, σ_unconf={s_unconf:.3f}, cal NLL={best_nll:.3f}")
te_confident = te_std <= threshold
te_sig = torch.where(te_confident, s_conf, s_unconf)
pmfs = gauss_pmf(te_mu, te_sig)
nll3, mn3, _ = compute_nll(pmfs, te_yt_g)
print(f"  Test: median={nll3:.3f} ({nll3-base_nll:+.3f}), mean={mn3:.3f}")
print(f"  Confident: {te_confident.sum().item()}/{len(te_confident)} ({100*te_confident.float().mean():.0f}%)")

# ══════════════════════════════════════════════════════════════════════════
# APPROACH 4: Per-model PMF geometric mean (instead of averaging deltas)
# Each model gets its own Gaussian → geometric mean of 10 PMFs
# ══════════════════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print("4. Geometric mean of per-model PMFs (not averaging deltas)")
print(f"{'='*60}")
best_nll = 999; best_s = 0
for s_int in range(5, 25):
    s = s_int / 1000.0
    # Each model's prediction → its own PMF
    log_pmf_sum = torch.zeros(len(ca_yt_g), N_BINS, device=DEVICE)
    for pred_i in ca_preds:
        mu_i = ca_lv_g + pred_i
        pmf_i = gauss_pmf(mu_i, torch.full_like(mu_i, s))
        log_pmf_sum += torch.log(pmf_i)
    pmf = torch.exp(log_pmf_sum / len(models))
    pmf = pmf / pmf.sum(dim=1, keepdim=True)
    nll, _, _ = compute_nll(pmf, ca_yt_g)
    if nll < best_nll: best_nll = nll; best_s = s
    print(f"  σ={s:.3f}: cal NLL={nll:.3f}")
print(f"  Best: σ={best_s:.3f}, cal NLL={best_nll:.3f}")

log_pmf_sum = torch.zeros(len(te_yt_g), N_BINS, device=DEVICE)
for pred_i in te_preds:
    mu_i = te_lv_g + pred_i
    pmf_i = gauss_pmf(mu_i, torch.full_like(mu_i, best_s))
    log_pmf_sum += torch.log(pmf_i)
pmf = torch.exp(log_pmf_sum / len(models))
pmf = pmf / pmf.sum(dim=1, keepdim=True)
nll4, mn4, _ = compute_nll(pmf, te_yt_g)
print(f"  Test: median={nll4:.3f} ({nll4-base_nll:+.3f}), mean={mn4:.3f}")

# ══════════════════════════════════════════════════════════════════════════
# APPROACH 5: Per-model PMFs with per-model sigma (optimized jointly)
# ══════════════════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print("5. Arithmetic mean of per-model PMFs (PoE vs mixture)")
print(f"{'='*60}")
best_nll = 999; best_s = 0
for s_int in range(5, 25):
    s = s_int / 1000.0
    pmf_sum = torch.zeros(len(ca_yt_g), N_BINS, device=DEVICE)
    for pred_i in ca_preds:
        mu_i = ca_lv_g + pred_i
        pmf_i = gauss_pmf(mu_i, torch.full_like(mu_i, s))
        pmf_sum += pmf_i
    pmf = pmf_sum / len(models)
    pmf = pmf / pmf.sum(dim=1, keepdim=True)
    nll, _, _ = compute_nll(pmf, ca_yt_g)
    if nll < best_nll: best_nll = nll; best_s = s
    print(f"  σ={s:.3f}: cal NLL={nll:.3f}")
print(f"  Best: σ={best_s:.3f}, cal NLL={best_nll:.3f}")

pmf_sum = torch.zeros(len(te_yt_g), N_BINS, device=DEVICE)
for pred_i in te_preds:
    mu_i = te_lv_g + pred_i
    pmf_i = gauss_pmf(mu_i, torch.full_like(mu_i, best_s))
    pmf_sum += pmf_i
pmf = pmf_sum / len(models)
pmf = pmf / pmf.sum(dim=1, keepdim=True)
nll5, mn5, _ = compute_nll(pmf, te_yt_g)
print(f"  Test: median={nll5:.3f} ({nll5-base_nll:+.3f}), mean={mn5:.3f}")

# ══════════════════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print("SUMMARY — Test Set Results")
print(f"{'='*60}")
results = [
    ("Baseline (global σ=0.011)", base_nll, base_mn),
    ("1. σ = base + scale*ens_std", nll1, mn1),
    ("2. Geometric mean (sharp+wide)", nll2, mn2),
    ("3. Adaptive σ by confidence", nll3, mn3),
    ("4. Geo-mean of per-model PMFs", nll4, mn4),
    ("5. Arithmetic mean of per-model PMFs", nll5, mn5),
]
results.sort(key=lambda x: x[1])
for name, med, mn in results:
    delta = med - base_nll
    print(f"  {med:.3f} ({delta:+.3f})  mean={mn:.3f}  {name}")

print(f"\nTotal time: {time.time()-t0:.1f}s")
