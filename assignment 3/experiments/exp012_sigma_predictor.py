"""EXP-012: Per-sample sigma predictor.

Strategy:
- Load exp011 point predictor (already trained)
- Build multi-truncation cal set with exp011 residuals as targets
- Train small sigma-CNN: curve → σ
- Evaluate: test NLL with (exp011_μ, sigma_net_σ)

Key insight: cal set was NOT seen during exp011 training → unbiased residuals.
Multi-truncation cal set gives ~180k training examples for sigma net.
"""
import sys, io, time, math
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from src.data import load_train, load_eval, get_observed, ANCHORS
from src.fast_knn import truncnorm_pmf_batch, compute_nll, DEVICE
from src.submit import make_submission

t0 = time.time()
SEQ_LEN = 50
ANCHORS_f = ANCHORS.astype(np.float32)

# ── Shared architectures ────────────────────────────────────────────────────
class ResBlock(nn.Module):
    def __init__(self, ch, k=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch),
        )
    def forward(self, x): return torch.relu(self.net(x) + x)


class CurveNet(nn.Module):
    """Point predictor (exp011 architecture)."""
    def __init__(self, n_learners=12, emb_dim=16, ch=64):
        super().__init__()
        self.emb  = nn.Embedding(n_learners, emb_dim)
        self.stem = nn.Sequential(
            nn.Conv1d(1, ch, 5, padding=2), nn.BatchNorm1d(ch), nn.ReLU(),
        )
        self.body = nn.Sequential(
            ResBlock(ch), ResBlock(ch), ResBlock(ch), ResBlock(ch),
        )
        self.pool = nn.AdaptiveAvgPool1d(8)
        head_in = ch * 8 + emb_dim + 2
        self.head = nn.Sequential(
            nn.Linear(head_in, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.05),
            nn.Linear(128, 1),
        )
    def forward(self, seq, lid, meta):
        x = self.stem(seq.unsqueeze(1))
        x = self.body(x); x = self.pool(x).flatten(1)
        return self.head(torch.cat([x, self.emb(lid), meta[:, 1:]], 1)).squeeze(1)


class SigmaNet(nn.Module):
    """Per-sample sigma predictor (smaller model)."""
    def __init__(self, n_learners=12, emb_dim=8, ch=48):
        super().__init__()
        self.emb  = nn.Embedding(n_learners, emb_dim)
        self.stem = nn.Sequential(
            nn.Conv1d(1, ch, 5, padding=2), nn.BatchNorm1d(ch), nn.ReLU(),
        )
        self.body = nn.Sequential(ResBlock(ch), ResBlock(ch), ResBlock(ch))
        self.pool = nn.AdaptiveAvgPool1d(8)
        head_in = ch * 8 + emb_dim + 2
        self.head = nn.Sequential(
            nn.Linear(head_in, 128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )
        self.head[-1].bias.data.fill_(math.log(0.015))  # init to ~0.015

    def forward(self, seq, lid, meta):
        x = self.stem(seq.unsqueeze(1))
        x = self.body(x); x = self.pool(x).flatten(1)
        log_sigma = self.head(torch.cat([x, self.emb(lid), meta[:, 1:]], 1)).squeeze(1)
        return torch.clamp(torch.exp(log_sigma), 0.004, 0.15)


# ── Load data & splits ───────────────────────────────────────────────────────
data, learner = load_train()
rng = np.random.default_rng(42)
train_idx, cal_idx, test_idx = [], [], []
for lid in range(12):
    mask = np.where(learner == lid)[0]
    perm = rng.permutation(mask)
    n = len(perm); nt = int(n * 0.15)
    test_idx.extend(perm[:nt])
    cal_idx.extend(perm[nt:2*nt])
    train_idx.extend(perm[2*nt:])
train_idx, cal_idx, test_idx = map(np.array, [train_idx, cal_idx, test_idx])
print(f"Split: train={len(train_idx)} cal={len(cal_idx)} test={len(test_idx)}")


def build_examples(curve_indices, multi_truncate=True):
    seqs, lids, n_obs_a, last_anc_a, targets = [], [], [], [], []
    for ci in curve_indices:
        curve = data[ci]; valid = np.where(~np.isnan(curve))[0]
        if len(valid) < 17: continue
        lid = int(learner[ci]); vals = curve[valid].astype(np.float32)
        eps = range(max(10, len(valid)-50), len(valid)-16+1) if multi_truncate else [len(valid)-16]
        for ep in eps:
            kept = valid[:ep]; ti = kept[-1]+16
            if ti >= 137 or np.isnan(curve[ti]): continue
            n = ep
            seq = vals[max(0,n-SEQ_LEN):n]
            if len(seq) < SEQ_LEN:
                seq = np.concatenate([np.full(SEQ_LEN-len(seq), seq[0], dtype=np.float32), seq])
            seqs.append(seq); lids.append(lid)
            n_obs_a.append(min(n,50)/50.0)
            last_anc_a.append(float(ANCHORS_f[kept[-1]])/10000.0)
            targets.append(float(curve[ti]))
    seqs_a = np.stack(seqs).astype(np.float32)
    meta   = np.column_stack([lids, n_obs_a, last_anc_a]).astype(np.float32)
    return seqs_a, meta, np.array(targets, dtype=np.float32)


print("Building datasets...")
# Cal set: multi-truncation → unbiased sigma training data
cal_s, cal_m, cal_t = build_examples(cal_idx, multi_truncate=True)
# Test set: single truncation
te_s, te_m, te_t   = build_examples(test_idx, multi_truncate=False)
print(f"  Cal(multi)={len(cal_t)}, Test={len(te_t)}")

# Single-truncation cal (for NLL evaluation)
cal_s1, cal_m1, cal_t1 = build_examples(cal_idx, multi_truncate=False)
print(f"  Cal(single)={len(cal_t1)}")


# ── Load exp011 point predictor ──────────────────────────────────────────────
mu_model = CurveNet().to(DEVICE)
ckpt = torch.load("experiments/exp011_model.pt", map_location=DEVICE)
mu_model.load_state_dict(ckpt["state_dict"])
mu_model.eval()
global_sigma = ckpt["sigma"]
print(f"\nLoaded exp011 (global σ={global_sigma:.3f})")


def get_mu(seqs, meta):
    """Batch forward through mu_model."""
    s = torch.from_numpy(seqs).to(DEVICE)
    m = torch.from_numpy(meta).to(DEVICE)
    l = m[:, 0].long()
    with torch.no_grad():
        preds = []
        for i in range(0, len(s), 4096):
            preds.append(mu_model(s[i:i+4096], l[i:i+4096], m[i:i+4096]))
        return torch.cat(preds)


# Compute residuals on cal (multi-truncation) — UNBIASED since exp011 wasn't trained on cal
print("Computing exp011 residuals on cal set...")
cal_mu    = get_mu(cal_s, cal_m)
cal_tgt_g = torch.from_numpy(cal_t).to(DEVICE)
cal_res   = torch.abs(cal_mu - cal_tgt_g)   # shape (N,)

# Single-truncation for NLL eval
cal_mu1   = get_mu(cal_s1, cal_m1)
cal_tgt1  = torch.from_numpy(cal_t1).to(DEVICE)
te_mu     = get_mu(te_s, te_m)
te_tgt    = torch.from_numpy(te_t).to(DEVICE)

# Baseline NLL (global sigma)
pmfs = truncnorm_pmf_batch(te_mu, torch.full_like(te_mu, global_sigma)).cpu()
base_nll, _, _ = compute_nll(pmfs.to(DEVICE), te_tgt)
print(f"Baseline (global σ={global_sigma:.3f}): test NLL={base_nll:.3f}")


# ── Train sigma predictor ────────────────────────────────────────────────────
print("\n--- Training SigmaNet ---")
# Clamp targets to [0.004, 0.12] before log
eps_floor  = 1e-3   # prevent log(0) for perfectly predicted points
log_res    = torch.log(torch.clamp(cal_res, eps_floor, 0.15)).cpu().numpy()
cal_s_t    = torch.from_numpy(cal_s).to(DEVICE)
cal_m_t    = torch.from_numpy(cal_m).to(DEVICE)
cal_lid_t  = cal_m_t[:, 0].long()
log_res_t  = torch.from_numpy(log_res).to(DEVICE)

sigma_ds   = TensorDataset(cal_s_t, cal_lid_t, cal_m_t, log_res_t)
sigma_dl   = DataLoader(sigma_ds, batch_size=2048, shuffle=True, drop_last=False)

sigma_net = SigmaNet().to(DEVICE)
print(f"SigmaNet params: {sum(p.numel() for p in sigma_net.parameters()):,}")

opt = torch.optim.AdamW(sigma_net.parameters(), lr=3e-4, weight_decay=1e-3)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, epochs=30,
                                          steps_per_epoch=len(sigma_dl), pct_start=0.1)
best_cal_nll = 999; best_state = None; patience_ctr = 0

for epoch in range(30):
    sigma_net.train()
    el = 0; nb = 0
    for sb, lb, mb, log_r_b in sigma_dl:
        pred_sigma   = sigma_net(sb, lb, mb)
        log_pred_sig = torch.log(pred_sigma)
        loss = nn.functional.huber_loss(log_pred_sig, log_r_b, delta=0.5)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(sigma_net.parameters(), 1.0)
        opt.step(); sch.step(); el += loss.item(); nb += 1

    sigma_net.eval()
    with torch.no_grad():
        # Evaluate NLL on single-truncation cal
        batch_size = 4096
        cal_sigma_preds = []
        for i in range(0, len(cal_s1), batch_size):
            sb = torch.from_numpy(cal_s1[i:i+batch_size]).to(DEVICE)
            mb = torch.from_numpy(cal_m1[i:i+batch_size]).to(DEVICE)
            lb = mb[:, 0].long()
            cal_sigma_preds.append(sigma_net(sb, lb, mb))
        cal_sigma_t = torch.cat(cal_sigma_preds)
        pmfs = truncnorm_pmf_batch(cal_mu1, cal_sigma_t)
        cal_nll, _, _ = compute_nll(pmfs, cal_tgt1)

        # Test
        te_sigma_preds = []
        for i in range(0, len(te_s), batch_size):
            sb = torch.from_numpy(te_s[i:i+batch_size]).to(DEVICE)
            mb = torch.from_numpy(te_m[i:i+batch_size]).to(DEVICE)
            lb = mb[:, 0].long()
            te_sigma_preds.append(sigma_net(sb, lb, mb))
        te_sigma_t = torch.cat(te_sigma_preds)
        pmfs_te = truncnorm_pmf_batch(te_mu, te_sigma_t)
        te_nll, _, _ = compute_nll(pmfs_te, te_tgt)
        sig_stats = te_sigma_t.cpu()
        sig_stats = (sig_stats.min().item(), sig_stats.median().item(), sig_stats.max().item())

    improved = cal_nll < best_cal_nll
    if improved:
        best_cal_nll = cal_nll; best_state = {k: v.clone() for k, v in sigma_net.state_dict().items()}
        patience_ctr = 0
    else:
        patience_ctr += 1

    if epoch % 3 == 0 or improved:
        print(f"  ep {epoch:2d}: loss={el/nb:.4f}  cal_NLL={cal_nll:.3f}  "
              f"te_NLL={te_nll:.3f}  σ=[{sig_stats[0]:.3f},{sig_stats[1]:.3f},{sig_stats[2]:.3f}]"
              f"{'  *' if improved else ''}")
    if patience_ctr >= 8:
        print(f"  Early stop at epoch {epoch}"); break

# Load best and final eval
sigma_net.load_state_dict(best_state)
sigma_net.eval()
with torch.no_grad():
    te_sig_all = []
    for i in range(0, len(te_s), 4096):
        sb = torch.from_numpy(te_s[i:i+4096]).to(DEVICE)
        mb = torch.from_numpy(te_m[i:i+4096]).to(DEVICE)
        lb = mb[:, 0].long()
        te_sig_all.append(sigma_net(sb, lb, mb))
    te_sigma_final = torch.cat(te_sig_all)

# Apply calibration: scale all sigmas by a factor found on cal set
print("\n--- Sigma calibration scaling ---")
best_scale = 1.0; best_cal = 999
with torch.no_grad():
    cal_sig_all = []
    for i in range(0, len(cal_s1), 4096):
        sb = torch.from_numpy(cal_s1[i:i+4096]).to(DEVICE)
        mb = torch.from_numpy(cal_m1[i:i+4096]).to(DEVICE)
        lb = mb[:, 0].long()
        cal_sig_all.append(sigma_net(sb, lb, mb))
    cal_sigma_final = torch.cat(cal_sig_all)

for scale in [s/10 for s in range(5, 25)]:
    pmfs = truncnorm_pmf_batch(cal_mu1, cal_sigma_final * scale)
    nll, _, _ = compute_nll(pmfs, cal_tgt1)
    if nll < best_cal:
        best_cal = nll; best_scale = scale
print(f"  Best scale={best_scale:.1f}  cal_NLL={best_cal:.3f}")

te_sigma_scaled = te_sigma_final * best_scale
pmfs = truncnorm_pmf_batch(te_mu, te_sigma_scaled)
te_nll_final, te_mean_final, _ = compute_nll(pmfs, te_tgt)
te_stats = te_sigma_scaled.cpu()
print(f"  σ: min={te_stats.min():.4f} median={te_stats.median():.4f} max={te_stats.max():.4f}")

print(f"\n=== RESULTS ===")
print(f"Baseline (global σ={global_sigma:.3f}): test NLL = {base_nll:.3f}")
print(f"Per-sample sigma (scale={best_scale:.1f}): test NLL = {te_nll_final:.3f} (mean={te_mean_final:.3f})")
print(f"  cal NLL = {best_cal:.3f}  gap = {te_nll_final-best_cal:+.3f}")
improvement = base_nll - te_nll_final
print(f"  Improvement: {improvement:+.3f}")

# Save model
torch.save({"sigma_state": best_state, "scale": best_scale, "seq_len": SEQ_LEN},
           "experiments/exp012_sigma_model.pt")
print(f"\nDone in {time.time()-t0:.1f}s")
