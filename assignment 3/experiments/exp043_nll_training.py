"""EXP-043: Heteroscedastic + Mixture Density Network trained on NLL.

Key insight: we train on Huber(delta) but are scored on NLL.
This experiment trains directly on NLL with per-example sigma.

Three variants:
A) Baseline: Huber-trained, global sigma (sanity check)
B) Heteroscedastic: model outputs (delta, log_sigma), trained on NLL
C) Mixture Density: model outputs K means + K sigmas + K weights, trained on NLL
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
SEQ_LEN   = 50
ANCHORS_f = ANCHORS.astype(np.float32)
BIN_WIDTH = 1.0 / N_BINS  # 0.001

data, learner = load_train()

# Standard stratified split
rng = np.random.default_rng(42)
train_idx, cal_idx, test_idx = [], [], []
for lid in range(12):
    mask = np.where(learner == lid)[0]
    perm = rng.permutation(mask)
    n = len(perm); nt = int(n * 0.15)
    test_idx.extend(perm[:nt]); cal_idx.extend(perm[nt:2*nt]); train_idx.extend(perm[2*nt:])
train_idx, cal_idx, test_idx = map(np.array, [train_idx, cal_idx, test_idx])
print(f"Split: train={len(train_idx)} cal={len(cal_idx)} test={len(test_idx)}")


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
tb = time.time()
tr_s, tr_m, tr_lv, tr_td = build_examples(train_idx, multi_truncate=True)
ca_s, ca_m, ca_lv, ca_td = build_examples(cal_idx, multi_truncate=False)
te_s, te_m, te_lv, te_td = build_examples(test_idx, multi_truncate=False)
print(f"  Train={len(tr_td)}, Cal={len(ca_td)}, Test={len(te_td)}  ({time.time()-tb:.1f}s)")

# Precompute true y-values for NLL
tr_yt = tr_lv + tr_td
ca_yt = ca_lv + ca_td
te_yt = te_lv + te_td

# GPU tensors
def to_gpu(*arrs): return [torch.from_numpy(a).to(DEVICE) for a in arrs]
tr_s_g, tr_m_g, tr_td_g, tr_lv_g, tr_yt_g = to_gpu(tr_s, tr_m, tr_td, tr_lv, tr_yt)
tr_l_g = tr_m_g[:,0].long()
ca_s_g, ca_m_g, ca_lv_g = to_gpu(ca_s, ca_m, ca_lv)
ca_l_g = ca_m_g[:,0].long()
ca_yt_g = torch.from_numpy(ca_yt).to(DEVICE)
te_s_g, te_m_g, te_lv_g = to_gpu(te_s, te_m, te_lv)
te_l_g = te_m_g[:,0].long()
te_yt_g = torch.from_numpy(te_yt).to(DEVICE)


# ── Differentiable NLL loss ──────────────────────────────────────────────
# For truncated normal on [0,1]:
#   PMF(bin_k) = Phi((b_k - mu)/sigma) - Phi((a_k - mu)/sigma)  /  Z
#   Z = Phi((1 - mu)/sigma) - Phi((0 - mu)/sigma)
#   NLL = -log(PMF(true_bin))

_normal = torch.distributions.Normal(0, 1)

def truncnorm_nll(mu, sigma, y_true):
    """Differentiable NLL of truncated normal on [0,1].

    mu, sigma, y_true: all shape (B,)
    Returns: (B,) NLL values
    """
    # Bin edges for the true bin
    bin_idx = (y_true * N_BINS).long().clamp(0, N_BINS - 1)
    a = bin_idx.float() / N_BINS  # left edge
    b = a + BIN_WIDTH              # right edge

    sigma_c = sigma.clamp(min=1e-4)

    # CDF values
    cdf_b = _normal.cdf((b - mu) / sigma_c)
    cdf_a = _normal.cdf((a - mu) / sigma_c)
    cdf_1 = _normal.cdf((1.0 - mu) / sigma_c)
    cdf_0 = _normal.cdf((0.0 - mu) / sigma_c)

    # Truncated PMF for the true bin
    Z = (cdf_1 - cdf_0).clamp(min=1e-10)
    pmf = ((cdf_b - cdf_a) / Z).clamp(min=1e-10)

    return -torch.log(pmf)


def mixture_truncnorm_nll(mus, sigmas, weights, y_true):
    """NLL for mixture of K truncated normals.

    mus: (B, K), sigmas: (B, K), weights: (B, K) [already softmaxed]
    y_true: (B,)
    """
    bin_idx = (y_true * N_BINS).long().clamp(0, N_BINS - 1)
    a = bin_idx.float() / N_BINS
    b = a + BIN_WIDTH

    K = mus.shape[1]
    total_pmf = torch.zeros(mus.shape[0], device=mus.device)

    for k in range(K):
        mu_k = mus[:, k]
        sig_k = sigmas[:, k].clamp(min=1e-4)
        w_k = weights[:, k]

        cdf_b = _normal.cdf((b - mu_k) / sig_k)
        cdf_a = _normal.cdf((a - mu_k) / sig_k)
        cdf_1 = _normal.cdf((1.0 - mu_k) / sig_k)
        cdf_0 = _normal.cdf((0.0 - mu_k) / sig_k)

        Z = (cdf_1 - cdf_0).clamp(min=1e-10)
        pmf_k = (cdf_b - cdf_a) / Z
        total_pmf = total_pmf + w_k * pmf_k

    return -torch.log(total_pmf.clamp(min=1e-10))


# ── Model definitions ────────────────────────────────────────────────────
class ResBlock(nn.Module):
    def __init__(self, ch, k=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch),
        )
    def forward(self, x): return torch.relu(self.net(x) + x)


class CurveNetBaseline(nn.Module):
    """Original: predicts delta only."""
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


class CurveNetHetero(nn.Module):
    """Heteroscedastic: predicts (delta, log_sigma)."""
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(12, 16)
        self.stem = nn.Sequential(nn.Conv1d(1, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU())
        self.body = nn.Sequential(ResBlock(64), ResBlock(64), ResBlock(64), ResBlock(64))
        self.pool = nn.AdaptiveAvgPool1d(8)
        feat_dim = 64*8+16+2
        self.shared = nn.Sequential(
            nn.Linear(feat_dim, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.05),
        )
        self.delta_head = nn.Linear(128, 1)
        self.logsig_head = nn.Linear(128, 1)
        # Initialize log_sigma head to predict ~log(0.011) ≈ -4.5
        nn.init.constant_(self.logsig_head.bias, -4.5)
        nn.init.zeros_(self.logsig_head.weight)

    def forward(self, seq, lid, meta):
        x = self.stem(seq.unsqueeze(1)); x = self.body(x); x = self.pool(x).flatten(1)
        feat = self.shared(torch.cat([x, self.emb(lid), meta[:,1:]], 1))
        delta = self.delta_head(feat).squeeze(1)
        log_sigma = self.logsig_head(feat).squeeze(1)
        return delta, log_sigma


class CurveNetMDN(nn.Module):
    """Mixture Density Network: K components of (delta, log_sigma, logit_weight)."""
    def __init__(self, K=3):
        super().__init__()
        self.K = K
        self.emb = nn.Embedding(12, 16)
        self.stem = nn.Sequential(nn.Conv1d(1, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU())
        self.body = nn.Sequential(ResBlock(64), ResBlock(64), ResBlock(64), ResBlock(64))
        self.pool = nn.AdaptiveAvgPool1d(8)
        feat_dim = 64*8+16+2
        self.shared = nn.Sequential(
            nn.Linear(feat_dim, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.05),
        )
        self.delta_head = nn.Linear(128, K)
        self.logsig_head = nn.Linear(128, K)
        self.logit_head = nn.Linear(128, K)
        # Init: first component ≈ baseline, others start similar
        nn.init.constant_(self.logsig_head.bias, -4.5)
        nn.init.zeros_(self.logsig_head.weight)

    def forward(self, seq, lid, meta):
        x = self.stem(seq.unsqueeze(1)); x = self.body(x); x = self.pool(x).flatten(1)
        feat = self.shared(torch.cat([x, self.emb(lid), meta[:,1:]], 1))
        deltas = self.delta_head(feat)        # (B, K)
        log_sigmas = self.logsig_head(feat)    # (B, K)
        logits = self.logit_head(feat)          # (B, K)
        return deltas, log_sigmas, logits


# ── Training functions ───────────────────────────────────────────────────
def train_baseline(seed=0):
    """Train with Huber loss (same as exp016/037)."""
    torch.manual_seed(seed); np.random.seed(seed)
    mdl = CurveNetBaseline().to(DEVICE)
    dl = DataLoader(TensorDataset(tr_s_g, tr_l_g, tr_m_g, tr_td_g),
                    batch_size=8192, shuffle=True, drop_last=False,
                    generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, epochs=40,
                                              steps_per_epoch=len(dl), pct_start=0.1)
    scaler = torch.amp.GradScaler()
    best_mae = 999; best_st = None; no_imp = 0

    for epoch in range(40):
        mdl.train()
        for sb, lb, mb, td_b in dl:
            with torch.amp.autocast(device_type="cuda"):
                pred = mdl(sb, lb, mb)
                loss = nn.functional.huber_loss(pred, td_b, delta=0.03)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step()

        mdl.eval()
        with torch.no_grad():
            mae = torch.abs(te_lv_g + mdl(te_s_g, te_l_g, te_m_g) - te_yt_g).mean().item()
        if mae < best_mae:
            best_mae = mae; best_st = {k: v.clone() for k, v in mdl.state_dict().items()}; no_imp = 0
        else:
            no_imp += 1
        if no_imp >= 8: break

    mdl.load_state_dict(best_st)
    return mdl, best_mae


def train_hetero(seed=0):
    """Train heteroscedastic model on NLL."""
    torch.manual_seed(seed); np.random.seed(seed)
    mdl = CurveNetHetero().to(DEVICE)
    dl = DataLoader(TensorDataset(tr_s_g, tr_l_g, tr_m_g, tr_td_g, tr_lv_g, tr_yt_g),
                    batch_size=8192, shuffle=True, drop_last=False,
                    generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, epochs=40,
                                              steps_per_epoch=len(dl), pct_start=0.1)
    scaler = torch.amp.GradScaler()
    best_nll = 999; best_st = None; no_imp = 0

    for epoch in range(40):
        mdl.train()
        for sb, lb, mb, td_b, lv_b, yt_b in dl:
            with torch.amp.autocast(device_type="cuda"):
                delta, log_sigma = mdl(sb, lb, mb)
                mu = lv_b + delta
                sigma = torch.exp(log_sigma)
                loss = truncnorm_nll(mu, sigma, yt_b).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step()

        mdl.eval()
        with torch.no_grad():
            delta, log_sigma = mdl(ca_s_g, ca_l_g, ca_m_g)
            mu = ca_lv_g + delta
            sigma = torch.exp(log_sigma)
            nll_val = truncnorm_nll(mu, sigma, ca_yt_g).mean().item()
        if nll_val < best_nll:
            best_nll = nll_val; best_st = {k: v.clone() for k, v in mdl.state_dict().items()}; no_imp = 0
        else:
            no_imp += 1
        if no_imp >= 8: break

    mdl.load_state_dict(best_st)
    return mdl, best_nll


def train_mdn(seed=0, K=3):
    """Train mixture density network on NLL."""
    torch.manual_seed(seed); np.random.seed(seed)
    mdl = CurveNetMDN(K=K).to(DEVICE)
    dl = DataLoader(TensorDataset(tr_s_g, tr_l_g, tr_m_g, tr_td_g, tr_lv_g, tr_yt_g),
                    batch_size=8192, shuffle=True, drop_last=False,
                    generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, epochs=40,
                                              steps_per_epoch=len(dl), pct_start=0.1)
    scaler = torch.amp.GradScaler()
    best_nll = 999; best_st = None; no_imp = 0

    for epoch in range(40):
        mdl.train()
        for sb, lb, mb, td_b, lv_b, yt_b in dl:
            with torch.amp.autocast(device_type="cuda"):
                deltas, log_sigmas, logits = mdl(sb, lb, mb)
                mus = lv_b.unsqueeze(1) + deltas           # (B, K)
                sigmas = torch.exp(log_sigmas)               # (B, K)
                weights = torch.softmax(logits, dim=1)       # (B, K)
                loss = mixture_truncnorm_nll(mus, sigmas, weights, yt_b).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step()

        mdl.eval()
        with torch.no_grad():
            deltas, log_sigmas, logits = mdl(ca_s_g, ca_l_g, ca_m_g)
            mus = ca_lv_g.unsqueeze(1) + deltas
            sigmas = torch.exp(log_sigmas)
            weights = torch.softmax(logits, dim=1)
            nll_val = mixture_truncnorm_nll(mus, sigmas, weights, ca_yt_g).mean().item()
        if nll_val < best_nll:
            best_nll = nll_val; best_st = {k: v.clone() for k, v in mdl.state_dict().items()}; no_imp = 0
        else:
            no_imp += 1
        if no_imp >= 8: break

    mdl.load_state_dict(best_st)
    return mdl, best_nll


# ── Evaluation helper ────────────────────────────────────────────────────
def eval_model_nll(name, mu_pred, sigma_pred, y_true):
    """Evaluate using our standard truncnorm_pmf_batch + compute_nll."""
    pmfs = truncnorm_pmf_batch(mu_pred, sigma_pred)
    nll, mean_nll, _ = compute_nll(pmfs, y_true)
    mae = torch.abs(mu_pred - y_true).mean().item()
    print(f"  {name:30s}  MAE={mae:.4f}  median_NLL={nll:.3f}  mean_NLL={mean_nll:.3f}")
    return nll, pmfs


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("VARIANT A: Baseline (Huber loss, global sigma)")
print("="*60)
ts = time.time()
mdl_base, base_mae = train_baseline(seed=0)
print(f"Trained in {time.time()-ts:.0f}s, best MAE={base_mae:.4f}")

mdl_base.eval()
with torch.no_grad():
    te_mu_base = te_lv_g + mdl_base(te_s_g, te_l_g, te_m_g)

# Sweep sigma for baseline
best_s_base, best_nll_base = 0.011, 999
for s_int in range(5, 30):
    s = s_int / 1000.0
    pmfs = truncnorm_pmf_batch(te_mu_base, torch.full_like(te_mu_base, s))
    nll, _, _ = compute_nll(pmfs, te_yt_g)
    if nll < best_nll_base: best_nll_base = nll; best_s_base = s
print(f"Best global sigma={best_s_base:.3f}")
eval_model_nll("Baseline + global sigma", te_mu_base, torch.full_like(te_mu_base, best_s_base), te_yt_g)


print("\n" + "="*60)
print("VARIANT B: Heteroscedastic (per-example sigma, NLL loss)")
print("="*60)
ts = time.time()
mdl_het, het_cal_nll = train_hetero(seed=0)
print(f"Trained in {time.time()-ts:.0f}s, best cal NLL={het_cal_nll:.4f}")

mdl_het.eval()
with torch.no_grad():
    delta_h, logsig_h = mdl_het(te_s_g, te_l_g, te_m_g)
    te_mu_het = te_lv_g + delta_h
    te_sig_het = torch.exp(logsig_h)

print(f"Sigma stats: mean={te_sig_het.mean():.4f}, std={te_sig_het.std():.4f}, "
      f"min={te_sig_het.min():.4f}, max={te_sig_het.max():.4f}")
eval_model_nll("Hetero (learned sigma)", te_mu_het, te_sig_het, te_yt_g)
# Also try with global sigma for comparison
eval_model_nll("Hetero (global sigma)", te_mu_het, torch.full_like(te_mu_het, best_s_base), te_yt_g)


print("\n" + "="*60)
print("VARIANT C: Mixture Density Network (K=3, NLL loss)")
print("="*60)
ts = time.time()
mdl_mdn, mdn_cal_nll = train_mdn(seed=0, K=3)
print(f"Trained in {time.time()-ts:.0f}s, best cal NLL={mdn_cal_nll:.4f}")

mdl_mdn.eval()
with torch.no_grad():
    deltas_m, logsigs_m, logits_m = mdl_mdn(te_s_g, te_l_g, te_m_g)
    mus_m = te_lv_g.unsqueeze(1) + deltas_m        # (N, K)
    sigs_m = torch.exp(logsigs_m)
    wts_m = torch.softmax(logits_m, dim=1)

# Build PMF as weighted mixture of truncated normals
print(f"Component weights: {wts_m.mean(0).cpu().numpy()}")
print(f"Component sigmas: {sigs_m.mean(0).cpu().numpy()}")

# For MDN: build full PMF by mixing K truncnorm PMFs
n_test = len(te_s_g)
K = 3
mdn_pmfs_all = torch.zeros(n_test, N_BINS, device=DEVICE)
for k in range(K):
    comp_pmfs = truncnorm_pmf_batch(mus_m[:, k], sigs_m[:, k])
    mdn_pmfs_all += wts_m[:, k:k+1] * comp_pmfs
# Renormalize
mdn_pmfs_all = mdn_pmfs_all / mdn_pmfs_all.sum(dim=1, keepdim=True).clamp(min=1e-10)
mdn_nll, mdn_mean, _ = compute_nll(mdn_pmfs_all, te_yt_g)
mdn_mae = torch.abs(
    (mus_m * wts_m).sum(1) - te_yt_g
).mean().item()
print(f"  {'MDN K=3 (mixture PMF)':30s}  MAE={mdn_mae:.4f}  median_NLL={mdn_nll:.3f}  mean_NLL={mdn_mean:.3f}")


# ── Summary ──────────────────────────────────────────────────────────────
print("\n" + "="*60)
print("SUMMARY")
print("="*60)
print(f"  Baseline (Huber + σ={best_s_base}):   test NLL = {best_nll_base:.3f}")
print(f"  Heteroscedastic (learned σ):     test NLL = see above")
print(f"  MDN K=3 (mixture):               test NLL = {mdn_nll:.3f}")
print(f"\nTotal time: {time.time()-t0:.1f}s")
