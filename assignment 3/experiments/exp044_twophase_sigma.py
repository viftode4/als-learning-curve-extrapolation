"""EXP-044: Two-phase heteroscedastic.

Phase 1: Load Huber-trained models (exp037) — already have great point predictions.
Phase 2: Attach a small sigma head, freeze backbone, train only sigma on NLL.

This prevents the "sigma inflation" problem from exp043.
"""
import sys, time
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from src.data import load_train, load_eval, get_observed, ANCHORS, N_BINS
from src.fast_knn import truncnorm_pmf_batch, compute_nll, DEVICE
from src.submit import make_submission
from pathlib import Path

t0 = time.time()
SEQ_LEN = 50
ANCHORS_f = ANCHORS.astype(np.float32)
BIN_WIDTH = 1.0 / N_BINS

data, learner = load_train()

# Standard split
rng = np.random.default_rng(42)
train_idx, cal_idx, test_idx = [], [], []
for lid in range(12):
    mask = np.where(learner == lid)[0]
    perm = rng.permutation(mask)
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
            last_val = float(raw[-1])
            delta = float(curve[ti]) - last_val
            seqs.append(raw); lids.append(lid)
            n_obs_a.append(min(n,50)/50.0)
            last_anc_a.append(float(ANCHORS_f[kept[-1]])/10000.0)
            last_vals.append(last_val); targets_delta.append(delta)
    seqs_a = np.stack(seqs).astype(np.float32)
    meta = np.column_stack([lids, n_obs_a, last_anc_a]).astype(np.float32)
    return seqs_a, meta, np.array(last_vals, np.float32), np.array(targets_delta, np.float32)


print("Building datasets...")
tr_s, tr_m, tr_lv, tr_td = build_examples(train_idx, multi_truncate=True)
ca_s, ca_m, ca_lv, ca_td = build_examples(cal_idx, multi_truncate=False)
te_s, te_m, te_lv, te_td = build_examples(test_idx, multi_truncate=False)
print(f"  Train={len(tr_td)}, Cal={len(ca_td)}, Test={len(te_td)}")

tr_yt = tr_lv + tr_td; ca_yt = ca_lv + ca_td; te_yt = te_lv + te_td

def to_gpu(*arrs): return [torch.from_numpy(a).to(DEVICE) for a in arrs]
tr_s_g, tr_m_g, tr_lv_g, tr_yt_g = to_gpu(tr_s, tr_m, tr_lv, tr_yt)
tr_l_g = tr_m_g[:,0].long(); tr_td_g = torch.from_numpy(tr_td).to(DEVICE)
ca_s_g, ca_m_g, ca_lv_g, ca_yt_g = to_gpu(ca_s, ca_m, ca_lv, ca_yt)
ca_l_g = ca_m_g[:,0].long()
te_s_g, te_m_g, te_lv_g, te_yt_g = to_gpu(te_s, te_m, te_lv, te_yt)
te_l_g = te_m_g[:,0].long()


# ── Differentiable NLL ───────────────────────────────────────────────────
_normal = torch.distributions.Normal(0, 1)

def truncnorm_nll(mu, sigma, y_true):
    bin_idx = (y_true * N_BINS).long().clamp(0, N_BINS - 1)
    a = bin_idx.float() / N_BINS
    b = a + BIN_WIDTH
    sigma_c = sigma.clamp(min=1e-4)
    cdf_b = _normal.cdf((b - mu) / sigma_c)
    cdf_a = _normal.cdf((a - mu) / sigma_c)
    cdf_1 = _normal.cdf((1.0 - mu) / sigma_c)
    cdf_0 = _normal.cdf((0.0 - mu) / sigma_c)
    Z = (cdf_1 - cdf_0).clamp(min=1e-10)
    pmf = ((cdf_b - cdf_a) / Z).clamp(min=1e-10)
    return -torch.log(pmf)


# ── Load pre-trained models ─────────────────────────────────────────────
class ResBlock(nn.Module):
    def __init__(self, ch, k=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch),
        )
    def forward(self, x): return torch.relu(self.net(x) + x)

class CurveNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(12, 16)
        self.stem = nn.Sequential(nn.Conv1d(1, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU())
        self.body = nn.Sequential(ResBlock(64), ResBlock(64), ResBlock(64), ResBlock(64))
        self.pool = nn.AdaptiveAvgPool1d(8)
        self.head = nn.Sequential(
            nn.Linear(64*8+16+2, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.05),
            nn.Linear(128, 1),
        )
    def forward(self, seq, lid, meta):
        x = self.stem(seq.unsqueeze(1)); x = self.body(x); x = self.pool(x).flatten(1)
        return self.head(torch.cat([x, self.emb(lid), meta[:,1:]], 1)).squeeze(1)

    def get_features(self, seq, lid, meta):
        """Extract features before the final linear layer."""
        x = self.stem(seq.unsqueeze(1)); x = self.body(x); x = self.pool(x).flatten(1)
        feat = torch.cat([x, self.emb(lid), meta[:,1:]], 1)
        # Run through head except last layer
        for layer in list(self.head.children())[:-1]:
            feat = layer(feat)
        return feat  # (B, 128)


print("\n=== Loading exp037 models ===")
ckpt = torch.load("experiments/exp037_ensemble.pt", map_location=DEVICE)
models = []
for state in ckpt["states"]:
    m = CurveNet().to(DEVICE); m.load_state_dict(state); m.eval()
    models.append(m)
print(f"Loaded {len(models)} models, original sigma={ckpt['sigma']}")

# Baseline: ensemble with global sigma
with torch.no_grad():
    te_delta_ens = torch.stack([m(te_s_g, te_l_g, te_m_g) for m in models]).mean(0)
    ca_delta_ens = torch.stack([m(ca_s_g, ca_l_g, ca_m_g) for m in models]).mean(0)
te_mu_ens = te_lv_g + te_delta_ens
ca_mu_ens = ca_lv_g + ca_delta_ens

best_s_glob, best_nll_glob = 0.011, 999
for s_int in range(5, 30):
    s = s_int / 1000.0
    pmfs = truncnorm_pmf_batch(ca_mu_ens, torch.full_like(ca_mu_ens, s))
    nll, _, _ = compute_nll(pmfs, ca_yt_g)
    if nll < best_nll_glob: best_nll_glob = nll; best_s_glob = s

pmfs = truncnorm_pmf_batch(te_mu_ens, torch.full_like(te_mu_ens, best_s_glob))
te_nll_glob, te_mean_glob, _ = compute_nll(pmfs, te_yt_g)
te_mae = torch.abs(te_mu_ens - te_yt_g).mean().item()
print(f"\nBaseline: 10-model ensemble, global σ={best_s_glob:.3f}")
print(f"  MAE={te_mae:.4f}  median_NLL={te_nll_glob:.3f}  mean_NLL={te_mean_glob:.3f}")


# ── Approach 1: Ensemble disagreement → sigma ───────────────────────────
print("\n" + "="*60)
print("APPROACH 1: Ensemble disagreement → sigma (simple mapping)")
print("="*60)

# Compute ensemble disagreement (std across models)
with torch.no_grad():
    ca_preds_all = torch.stack([m(ca_s_g, ca_l_g, ca_m_g) for m in models])
    te_preds_all = torch.stack([m(te_s_g, te_l_g, te_m_g) for m in models])
    ca_std = ca_preds_all.std(0)
    te_std = te_preds_all.std(0)

# Check correlation between ensemble_std and actual error
with torch.no_grad():
    ca_errors = torch.abs(ca_mu_ens - ca_yt_g)
    te_errors = torch.abs(te_mu_ens - te_yt_g)

corr_ca = torch.corrcoef(torch.stack([ca_std, ca_errors]))[0,1].item()
corr_te = torch.corrcoef(torch.stack([te_std, te_errors]))[0,1].item()
print(f"Correlation(ensemble_std, |error|): cal={corr_ca:.3f}, test={corr_te:.3f}")

# Try: sigma = base_sigma + scale * ensemble_std
print("\nSweeping sigma = base + scale * ensemble_std...")
best_combo_nll = 999
best_base = best_scale = 0
for base_int in range(3, 20):
    base = base_int / 1000.0
    for scale_int in range(0, 50, 2):
        scale = scale_int / 100.0
        sig = base + scale * ca_std
        sig = sig.clamp(min=0.003, max=0.10)
        pmfs = truncnorm_pmf_batch(ca_mu_ens, sig)
        nll, _, _ = compute_nll(pmfs, ca_yt_g)
        if nll < best_combo_nll:
            best_combo_nll = nll; best_base = base; best_scale = scale

print(f"Best: base={best_base:.3f}, scale={best_scale:.2f}, cal_NLL={best_combo_nll:.3f}")

te_sig_simple = (best_base + best_scale * te_std).clamp(min=0.003, max=0.10)
pmfs = truncnorm_pmf_batch(te_mu_ens, te_sig_simple)
nll_simple, mean_simple, _ = compute_nll(pmfs, te_yt_g)
print(f"  Test: median_NLL={nll_simple:.3f}  mean_NLL={mean_simple:.3f}")
print(f"  vs global σ: {nll_simple - te_nll_glob:+.3f}")


# ── Approach 3: Per-learner sigma ────────────────────────────────────────
print("\n" + "="*60)
print("APPROACH 3: Per-learner sigma (12 sigma values)")
print("="*60)

# Even though per-learner sigma overfitted before, let's try with
# proper cal/test to see if there's signal

for split_name, mu_g, yt_g, lid_g in [("cal", ca_mu_ens, ca_yt_g, ca_m_g[:,0].long()),
                                        ("test", te_mu_ens, te_yt_g, te_m_g[:,0].long())]:
    per_learner = {}
    for lid in range(12):
        mask = lid_g == lid
        if mask.sum() == 0: continue
        best_s, best_n = 0.011, 999
        for s_int in range(3, 40):
            s = s_int / 1000.0
            pmfs = truncnorm_pmf_batch(mu_g[mask], torch.full((mask.sum(),), s, device=DEVICE))
            n, _, _ = compute_nll(pmfs, yt_g[mask])
            if n < best_n: best_n = n; best_s = s
        per_learner[lid] = (best_s, best_n)
    print(f"\n{split_name} per-learner sigmas:")
    for lid in range(12):
        s, n = per_learner[lid]
        print(f"  Learner {lid:2d}: σ={s:.3f}  NLL={n:.3f}")

# Apply cal-optimized per-learner sigmas to test
print("\nApplying cal-tuned per-learner sigmas to test...")
te_sig_pl = torch.full_like(te_mu_ens, best_s_glob)
ca_lid = ca_m_g[:,0].long()
te_lid = te_m_g[:,0].long()

per_learner_cal = {}
for lid in range(12):
    mask = ca_lid == lid
    if mask.sum() == 0: continue
    best_s, best_n = 0.011, 999
    for s_int in range(3, 40):
        s = s_int / 1000.0
        pmfs = truncnorm_pmf_batch(ca_mu_ens[mask], torch.full((mask.sum(),), s, device=DEVICE))
        n, _, _ = compute_nll(pmfs, ca_yt_g[mask])
        if n < best_n: best_n = n; best_s = s
    per_learner_cal[lid] = best_s
    te_sig_pl[te_lid == lid] = best_s

pmfs_pl = truncnorm_pmf_batch(te_mu_ens, te_sig_pl)
nll_pl, mean_pl, _ = compute_nll(pmfs_pl, te_yt_g)
print(f"Per-learner σ:  median_NLL={nll_pl:.3f}  mean_NLL={mean_pl:.3f}")
print(f"vs global σ:    {nll_pl - te_nll_glob:+.3f}")


print("\n" + "="*60)
print("FINAL SUMMARY")
print("="*60)
print(f"  Global σ={best_s_glob:.3f}:      median_NLL = {te_nll_glob:.3f}")
print(f"  Per-learner σ:           median_NLL = {nll_pl:.3f}  ({nll_pl - te_nll_glob:+.3f})")
print(f"  Ensemble-std mapping:    median_NLL = {nll_simple:.3f}  ({nll_simple - te_nll_glob:+.3f})")
print(f"\nTotal time: {time.time()-t0:.1f}s")
