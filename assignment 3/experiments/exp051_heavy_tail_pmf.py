"""EXP-051: Heavy-tailed PMF distributions.

Our residuals have kurtosis=21.7 — Gaussian is wrong.
Test Laplace, Student-t, and mixtures on EXISTING model predictions.
Zero retraining needed — just swap the PMF function.
"""
import sys, time
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from src.data import load_train, ANCHORS, N_BINS
from src.fast_knn import truncnorm_pmf_batch, compute_nll, DEVICE

t0 = time.time()
SEQ_LEN = 50; ANCHORS_f = ANCHORS.astype(np.float32)
BIN_EDGES_T = torch.linspace(0, 1, N_BINS + 1, device=DEVICE)
data, learner = load_train()

# Standard split (same as validation experiments)
rng = np.random.default_rng(42)
train_idx, cal_idx, test_idx = [], [], []
for lid in range(12):
    mask = np.where(learner == lid)[0]; perm = rng.permutation(mask)
    n = len(perm); nt = int(n * 0.15)
    test_idx.extend(perm[:nt]); cal_idx.extend(perm[nt:2*nt]); train_idx.extend(perm[2*nt:])
train_idx, cal_idx, test_idx = map(np.array, [train_idx, cal_idx, test_idx])

def build_examples(curve_indices, multi_truncate=True):
    seqs, lids, n_obs_a, last_anc_a, last_vals, targets_delta = [], [], [], [], [], []
    brng = np.random.default_rng(99)
    for ci in curve_indices:
        curve = data[ci]; valid = np.where(~np.isnan(curve))[0]
        if len(valid) < 17: continue
        lid = int(learner[ci]); vals = curve[valid].astype(np.float32)
        all_eps = list(range(max(10, len(valid)-50), len(valid)-16+1)) if multi_truncate else [len(valid)-16]
        if multi_truncate and len(all_eps) > 20:
            all_eps = list(brng.choice(all_eps, 20, replace=False))
        for ep in all_eps:
            kept = valid[:ep]; ti = kept[-1]+16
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

# ── Load exp037 ensemble (our best models) ────────────────────────────────
class ResBlock(nn.Module):
    def __init__(self, ch, k=5):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(ch,ch,k,padding=k//2),nn.BatchNorm1d(ch),nn.ReLU(),
                                  nn.Conv1d(ch,ch,k,padding=k//2),nn.BatchNorm1d(ch))
    def forward(self, x): return torch.relu(self.net(x)+x)

class CurveNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(12,16)
        self.stem=nn.Sequential(nn.Conv1d(1,64,5,padding=2),nn.BatchNorm1d(64),nn.ReLU())
        self.body=nn.Sequential(ResBlock(64),ResBlock(64),ResBlock(64),ResBlock(64))
        self.pool=nn.AdaptiveAvgPool1d(8)
        self.head=nn.Sequential(nn.Linear(64*8+16+2,256),nn.ReLU(),nn.Dropout(0.1),
                                nn.Linear(256,128),nn.ReLU(),nn.Dropout(0.05),nn.Linear(128,1))
    def forward(self,seq,lid,meta):
        x=self.stem(seq.unsqueeze(1));x=self.body(x);x=self.pool(x).flatten(1)
        return self.head(torch.cat([x,self.emb(lid),meta[:,1:]],1)).squeeze(1)

print("Loading exp037 ensemble...")
ckpt = torch.load("experiments/exp037_ensemble.pt", map_location=DEVICE)
models = []
for state in ckpt["states"]:
    m = CurveNet().to(DEVICE); m.load_state_dict(state); m.eval()
    models.append(m)
print(f"  Loaded {len(models)} models")

# ── Build cal and test data ───────────────────────────────────────────────
print("Building datasets...")
ca_s, ca_m, ca_lv, ca_td = build_examples(cal_idx, False)
te_s, te_m, te_lv, te_td = build_examples(test_idx, False)
print(f"  Cal={len(ca_td)}, Test={len(te_td)}")

def to_gpu(*a): return [torch.from_numpy(x).to(DEVICE) for x in a]
ca_s_g, ca_m_g, ca_lv_g = to_gpu(ca_s, ca_m, ca_lv); ca_l_g = ca_m_g[:,0].long()
ca_yt_g = ca_lv_g + torch.from_numpy(ca_td).to(DEVICE)
te_s_g, te_m_g, te_lv_g = to_gpu(te_s, te_m, te_lv); te_l_g = te_m_g[:,0].long()
te_yt_g = te_lv_g + torch.from_numpy(te_td).to(DEVICE)

# ── Get ensemble predictions ─────────────────────────────────────────────
with torch.no_grad():
    ca_mu = ca_lv_g + torch.stack([m(ca_s_g, ca_l_g, ca_m_g) for m in models]).mean(0)
    te_mu = te_lv_g + torch.stack([m(te_s_g, te_l_g, te_m_g) for m in models]).mean(0)

# ══════════════════════════════════════════════════════════════════════════
# PMF FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════

def trunc_gaussian_pmf(locs, scale):
    """Truncated Gaussian PMF (our current approach)."""
    edges = BIN_EDGES_T.unsqueeze(0)
    z = (edges - locs.unsqueeze(1)) / scale
    cdf = 0.5 * (1 + torch.erf(z / 1.4142135623730951))
    cdf_0 = cdf[:, 0:1]; cdf_1 = cdf[:, -1:]
    cdf = (cdf - cdf_0) / (cdf_1 - cdf_0 + 1e-10)
    pmf = torch.diff(cdf, dim=1).clamp(min=1e-10)
    return pmf / pmf.sum(dim=1, keepdim=True)

def trunc_laplace_pmf(locs, scale):
    """Truncated Laplace PMF. Heavier tails than Gaussian."""
    edges = BIN_EDGES_T.unsqueeze(0)  # (1, 1001)
    x = (edges - locs.unsqueeze(1)) / scale  # (N, 1001)
    # Laplace CDF: 0.5 + 0.5 * sign(x) * (1 - exp(-|x|))
    cdf = 0.5 + 0.5 * torch.sign(x) * (1 - torch.exp(-torch.abs(x)))
    # Truncate to [0, 1]
    cdf_0 = cdf[:, 0:1]; cdf_1 = cdf[:, -1:]
    cdf = (cdf - cdf_0) / (cdf_1 - cdf_0 + 1e-10)
    pmf = torch.diff(cdf, dim=1).clamp(min=1e-10)
    return pmf / pmf.sum(dim=1, keepdim=True)

def trunc_student_t_pmf(locs, scale, df):
    """Truncated Student-t PMF via numerical PDF integration."""
    edges = BIN_EDGES_T.unsqueeze(0)  # (1, 1001)
    # Use midpoints for PDF-based approach
    mids = (edges[:, :-1] + edges[:, 1:]) / 2  # (1, 1000)
    t = (mids - locs.unsqueeze(1)) / scale  # (N, 1000)
    # Student-t PDF: proportional to (1 + t^2/df)^(-(df+1)/2)
    log_pdf = -(df + 1) / 2 * torch.log(1 + t**2 / df)
    pmf = torch.exp(log_pdf)
    # Truncate: zero out anything outside [0,1] (already handled by edges)
    pmf = pmf.clamp(min=1e-10)
    return pmf / pmf.sum(dim=1, keepdim=True)

def trunc_logistic_pmf(locs, scale):
    """Truncated logistic PMF. Between Gaussian and Laplace in tail weight."""
    edges = BIN_EDGES_T.unsqueeze(0)
    x = (edges - locs.unsqueeze(1)) / scale
    cdf = torch.sigmoid(x)
    cdf_0 = cdf[:, 0:1]; cdf_1 = cdf[:, -1:]
    cdf = (cdf - cdf_0) / (cdf_1 - cdf_0 + 1e-10)
    pmf = torch.diff(cdf, dim=1).clamp(min=1e-10)
    return pmf / pmf.sum(dim=1, keepdim=True)

def mixture_pmf(locs, scale_narrow, scale_wide, mix_weight):
    """Mixture of narrow Gaussian + wide Gaussian. Handles heavy tails."""
    pmf_narrow = trunc_gaussian_pmf(locs, scale_narrow)
    pmf_wide = trunc_gaussian_pmf(locs, scale_wide)
    pmf = mix_weight * pmf_narrow + (1 - mix_weight) * pmf_wide
    return pmf / pmf.sum(dim=1, keepdim=True)

def gauss_laplace_mix(locs, scale_g, scale_l, mix_weight):
    """Mixture of Gaussian + Laplace."""
    pmf_g = trunc_gaussian_pmf(locs, scale_g)
    pmf_l = trunc_laplace_pmf(locs, scale_l)
    pmf = mix_weight * pmf_g + (1 - mix_weight) * pmf_l
    return pmf / pmf.sum(dim=1, keepdim=True)

# ══════════════════════════════════════════════════════════════════════════
# SWEEP ALL DISTRIBUTIONS
# ══════════════════════════════════════════════════════════════════════════

print(f"\n{'='*60}")
print("1. BASELINE: Truncated Gaussian (current approach)")
print(f"{'='*60}")
best_gauss_nll = 999; best_gauss_s = 0
for s_int in range(5, 35):
    s = s_int / 1000.0
    pmfs = trunc_gaussian_pmf(ca_mu, s)
    nll, mn, _ = compute_nll(pmfs, ca_yt_g)
    if nll < best_gauss_nll: best_gauss_nll = nll; best_gauss_s = s
print(f"  Best: σ={best_gauss_s:.3f}, cal NLL={best_gauss_nll:.3f}")
# Test
pmfs = trunc_gaussian_pmf(te_mu, best_gauss_s)
te_gauss_nll, te_gauss_mn, _ = compute_nll(pmfs, te_yt_g)
print(f"  Test: median NLL={te_gauss_nll:.3f}, mean NLL={te_gauss_mn:.3f}")

print(f"\n{'='*60}")
print("2. Truncated Laplace")
print(f"{'='*60}")
best_lap_nll = 999; best_lap_s = 0
for s_int in range(3, 50):
    s = s_int / 1000.0
    pmfs = trunc_laplace_pmf(ca_mu, s)
    nll, _, _ = compute_nll(pmfs, ca_yt_g)
    if nll < best_lap_nll: best_lap_nll = nll; best_lap_s = s
    if s_int <= 20 or nll < best_lap_nll + 0.01:
        print(f"  b={s:.3f}: cal NLL={nll:.3f}")
print(f"  Best: b={best_lap_s:.3f}, cal NLL={best_lap_nll:.3f}")
pmfs = trunc_laplace_pmf(te_mu, best_lap_s)
te_lap_nll, te_lap_mn, _ = compute_nll(pmfs, te_yt_g)
print(f"  Test: median NLL={te_lap_nll:.3f}, mean NLL={te_lap_mn:.3f}")

print(f"\n{'='*60}")
print("3. Truncated Logistic")
print(f"{'='*60}")
best_log_nll = 999; best_log_s = 0
for s_int in range(3, 40):
    s = s_int / 1000.0
    pmfs = trunc_logistic_pmf(ca_mu, s)
    nll, _, _ = compute_nll(pmfs, ca_yt_g)
    if nll < best_log_nll: best_log_nll = nll; best_log_s = s
print(f"  Best: s={best_log_s:.3f}, cal NLL={best_log_nll:.3f}")
pmfs = trunc_logistic_pmf(te_mu, best_log_s)
te_log_nll, te_log_mn, _ = compute_nll(pmfs, te_yt_g)
print(f"  Test: median NLL={te_log_nll:.3f}, mean NLL={te_log_mn:.3f}")

print(f"\n{'='*60}")
print("4. Truncated Student-t (various df)")
print(f"{'='*60}")
best_t_nll = 999; best_t_s = 0; best_t_df = 0
for df in [1, 2, 3, 5, 10, 20, 50]:
    for s_int in range(3, 40):
        s = s_int / 1000.0
        pmfs = trunc_student_t_pmf(ca_mu, s, df)
        nll, _, _ = compute_nll(pmfs, ca_yt_g)
        if nll < best_t_nll: best_t_nll = nll; best_t_s = s; best_t_df = df
    # Report best for this df
    best_for_df = 999; best_s_df = 0
    for s_int in range(3, 40):
        s = s_int / 1000.0
        pmfs = trunc_student_t_pmf(ca_mu, s, df)
        nll, _, _ = compute_nll(pmfs, ca_yt_g)
        if nll < best_for_df: best_for_df = nll; best_s_df = s
    print(f"  df={df:2d}: best s={best_s_df:.3f}, cal NLL={best_for_df:.3f}")
print(f"  Overall best: df={best_t_df}, s={best_t_s:.3f}, cal NLL={best_t_nll:.3f}")
pmfs = trunc_student_t_pmf(te_mu, best_t_s, best_t_df)
te_t_nll, te_t_mn, _ = compute_nll(pmfs, te_yt_g)
print(f"  Test: median NLL={te_t_nll:.3f}, mean NLL={te_t_mn:.3f}")

print(f"\n{'='*60}")
print("5. Gaussian Mixture (narrow + wide)")
print(f"{'='*60}")
best_mix_nll = 999; best_mix_params = None
for s_narrow in range(5, 20):
    sn = s_narrow / 1000.0
    for s_wide_mult in [3, 5, 8, 10, 15, 20]:
        sw = sn * s_wide_mult
        for w_int in range(50, 100, 5):
            w = w_int / 100.0
            pmfs = mixture_pmf(ca_mu, sn, sw, w)
            nll, _, _ = compute_nll(pmfs, ca_yt_g)
            if nll < best_mix_nll:
                best_mix_nll = nll; best_mix_params = (sn, sw, w)
sn, sw, w = best_mix_params
print(f"  Best: σ_narrow={sn:.3f}, σ_wide={sw:.3f}, w={w:.2f}, cal NLL={best_mix_nll:.3f}")
pmfs = mixture_pmf(te_mu, sn, sw, w)
te_mix_nll, te_mix_mn, _ = compute_nll(pmfs, te_yt_g)
print(f"  Test: median NLL={te_mix_nll:.3f}, mean NLL={te_mix_mn:.3f}")

print(f"\n{'='*60}")
print("6. Gaussian + Laplace Mixture")
print(f"{'='*60}")
best_gl_nll = 999; best_gl_params = None
for sg_int in range(5, 20):
    sg = sg_int / 1000.0
    for sl_int in range(5, 40, 2):
        sl = sl_int / 1000.0
        for w_int in range(30, 100, 5):
            w = w_int / 100.0
            pmfs = gauss_laplace_mix(ca_mu, sg, sl, w)
            nll, _, _ = compute_nll(pmfs, ca_yt_g)
            if nll < best_gl_nll:
                best_gl_nll = nll; best_gl_params = (sg, sl, w)
sg, sl, w = best_gl_params
print(f"  Best: σ_gauss={sg:.3f}, b_laplace={sl:.3f}, w_gauss={w:.2f}, cal NLL={best_gl_nll:.3f}")
pmfs = gauss_laplace_mix(te_mu, sg, sl, w)
te_gl_nll, te_gl_mn, _ = compute_nll(pmfs, te_yt_g)
print(f"  Test: median NLL={te_gl_nll:.3f}, mean NLL={te_gl_mn:.3f}")

# ══════════════════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print("SUMMARY — Test Set Results")
print(f"{'='*60}")
results = [
    ("Gaussian (baseline)", te_gauss_nll, te_gauss_mn),
    ("Laplace", te_lap_nll, te_lap_mn),
    ("Logistic", te_log_nll, te_log_mn),
    (f"Student-t (df={best_t_df})", te_t_nll, te_t_mn),
    ("Gaussian mixture", te_mix_nll, te_mix_mn),
    ("Gaussian+Laplace mix", te_gl_nll, te_gl_mn),
]
results.sort(key=lambda x: x[1])
for name, med, mn in results:
    delta = med - te_gauss_nll
    print(f"  {med:.3f} ({delta:+.3f})  mean={mn:.3f}  {name}")

print(f"\nTotal time: {time.time()-t0:.1f}s")
