"""EXP-038: Data-augmented CNN ensemble.

Adds noise augmentation and random anchor masking to reduce overfitting.
Local→Kaggle gap of 0.023 suggests slight overfitting.

Changes vs EXP-016/037:
- Gaussian noise on input y-values (configurable σ_noise)
- Random anchor masking (drop 5% of positions)
- Train 5 seeds, combine with exp037 models for final ensemble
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
SEQ_LEN     = 50
N_ENS       = 5
SEEDS       = [100, 107, 114, 121, 128]  # Different from exp037 seeds
NOISE_STD   = 0.003    # Gaussian noise on y-values
MASK_RATE   = 0.05     # Drop 5% of sequence positions
ANCHORS_f   = ANCHORS.astype(np.float32)
OUT_DIR     = Path(__file__).resolve().parent.parent / "submissions"

data, learner = load_train()

# Same stratified split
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
    """Same as exp016."""
    seqs, lids, n_obs_a, last_anc_a, last_vals, targets_delta = [], [], [], [], [], []
    for ci in curve_indices:
        curve = data[ci]; valid = np.where(~np.isnan(curve))[0]
        if len(valid) < 17: continue
        lid = int(learner[ci]); vals = curve[valid].astype(np.float32)
        eps = range(max(10, len(valid)-50), len(valid)-16+1) if multi_truncate else [len(valid)-16]
        for ep in eps:
            kept = valid[:ep]; ti = kept[-1]+16
            if ti >= 137 or np.isnan(curve[ti]): continue
            n = ep; raw = vals[max(0,n-SEQ_LEN):n]
            if len(raw) < SEQ_LEN:
                raw = np.concatenate([np.full(SEQ_LEN-len(raw), raw[0], np.float32), raw])
            last_val = float(raw[-1])
            delta    = float(curve[ti]) - last_val
            seqs.append(raw); lids.append(lid)
            n_obs_a.append(min(n,50)/50.0)
            last_anc_a.append(float(ANCHORS_f[kept[-1]])/10000.0)
            last_vals.append(last_val)
            targets_delta.append(delta)
    seqs_a = np.stack(seqs).astype(np.float32)
    meta   = np.column_stack([lids, n_obs_a, last_anc_a]).astype(np.float32)
    lv_a   = np.array(last_vals, dtype=np.float32)
    tgt_a  = np.array(targets_delta, dtype=np.float32)
    return seqs_a, meta, lv_a, tgt_a


print("Building datasets...")
tb = time.time()
tr_s, tr_m, tr_lv, tr_td = build_examples(train_idx, multi_truncate=True)
ca_s, ca_m, ca_lv, ca_td = build_examples(cal_idx,   multi_truncate=False)
te_s, te_m, te_lv, te_td = build_examples(test_idx,  multi_truncate=False)
print(f"  Train={len(tr_td)}, Cal={len(ca_td)}, Test={len(te_td)}  ({time.time()-tb:.1f}s)")

ca_yt = ca_lv + ca_td
te_yt = te_lv + te_td

def to_gpu(*arrs): return [torch.from_numpy(a).to(DEVICE) for a in arrs]
tr_s_g, tr_m_g, tr_td_g = to_gpu(tr_s, tr_m, tr_td); tr_l_g = tr_m_g[:,0].long()
ca_s_g, ca_m_g, ca_td_g, ca_lv_g = to_gpu(ca_s, ca_m, ca_td, ca_lv); ca_l_g = ca_m_g[:,0].long()
te_s_g, te_m_g, te_td_g, te_lv_g = to_gpu(te_s, te_m, te_td, te_lv); te_l_g = te_m_g[:,0].long()
ca_yt_g = ca_lv_g + ca_td_g
te_yt_g = te_lv_g + te_td_g


class ResBlock(nn.Module):
    def __init__(self, ch, k=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch),
        )
    def forward(self, x): return torch.relu(self.net(x) + x)

class CurveNet(nn.Module):
    def __init__(self, n_learners=12, emb_dim=16, ch=64):
        super().__init__()
        self.emb  = nn.Embedding(n_learners, emb_dim)
        self.stem = nn.Sequential(nn.Conv1d(1, ch, 5, padding=2), nn.BatchNorm1d(ch), nn.ReLU())
        self.body = nn.Sequential(ResBlock(ch), ResBlock(ch), ResBlock(ch), ResBlock(ch))
        self.pool = nn.AdaptiveAvgPool1d(8)
        head_in = ch*8 + emb_dim + 2
        self.head = nn.Sequential(
            nn.Linear(head_in, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.05),
            nn.Linear(128, 1),
        )
    def forward(self, seq, lid, meta):
        x = self.stem(seq.unsqueeze(1)); x = self.body(x); x = self.pool(x).flatten(1)
        return self.head(torch.cat([x, self.emb(lid), meta[:,1:]], 1)).squeeze(1)


def augment_batch(seq_batch, noise_std=NOISE_STD, mask_rate=MASK_RATE):
    """Apply noise and masking augmentation to a batch of sequences."""
    # Gaussian noise on y-values
    noise = torch.randn_like(seq_batch) * noise_std
    seq_aug = seq_batch + noise

    # Random masking: replace masked positions with previous value (forward fill)
    if mask_rate > 0:
        mask = torch.rand_like(seq_batch) < mask_rate
        # For masked positions, use the value from the previous position
        # Shift right and use original value where not masked
        prev_vals = torch.cat([seq_aug[:, :1], seq_aug[:, :-1]], dim=1)
        seq_aug = torch.where(mask, prev_vals, seq_aug)

    return seq_aug.clamp(0, 1)


def train_model(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    mdl = CurveNet().to(DEVICE)
    dl  = DataLoader(TensorDataset(tr_s_g, tr_l_g, tr_m_g, tr_td_g),
                     batch_size=8192, shuffle=True, drop_last=False,
                     generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, epochs=40,
                                              steps_per_epoch=len(dl), pct_start=0.1)
    scaler = torch.amp.GradScaler()
    best_cal = 999; best_st = None; no_imp = 0

    for epoch in range(40):
        mdl.train()
        for sb, lb, mb, td_b in dl:
            sb_aug = augment_batch(sb)
            with torch.amp.autocast(device_type="cuda"):
                delta_pred = mdl(sb_aug, lb, mb)
                loss = nn.functional.huber_loss(delta_pred, td_b, delta=0.03)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sch.step()

        mdl.eval()
        with torch.no_grad():
            cd = mdl(ca_s_g, ca_l_g, ca_m_g)
            cy = ca_lv_g + cd
            cm = torch.abs(cy - ca_yt_g).mean().item()
        if cm < best_cal:
            best_cal = cm; best_st = {k: v.clone() for k, v in mdl.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
        if no_imp >= 8:
            break

    mdl.load_state_dict(best_st)
    return mdl, best_cal


# ── Train augmented models ───────────────────────────────────────────────
print(f"\n=== Training {N_ENS} augmented models (noise={NOISE_STD}, mask={MASK_RATE}) ===")
models = []
for i, seed in enumerate(SEEDS):
    ts = time.time()
    print(f"\nModel {i+1}/{N_ENS} (seed={seed})...")
    mdl, best_cal = train_model(seed=seed)
    mdl.eval()
    models.append(mdl)
    with torch.no_grad():
        td_p = mdl(te_s_g, te_l_g, te_m_g)
        ty_p = te_lv_g + td_p
        mae  = torch.abs(ty_p - te_yt_g).mean().item()
    print(f"  best_cal_MAE={best_cal:.4f}  test_MAE={mae:.4f}  ({time.time()-ts:.0f}s)")


# ── Evaluate augmented ensemble alone ─────────────────────────────────────
print("\n=== Augmented ensemble evaluation ===")
with torch.no_grad():
    ca_aug = torch.stack([m(ca_s_g, ca_l_g, ca_m_g) for m in models]).mean(0)
    te_aug = torch.stack([m(te_s_g, te_l_g, te_m_g) for m in models]).mean(0)

ca_y_aug = ca_lv_g + ca_aug
te_y_aug = te_lv_g + te_aug
print(f"Augmented 5-ens MAE: {torch.abs(te_y_aug - te_yt_g).mean():.4f}")

# ── Try combining with exp037 if available ────────────────────────────────
try:
    ckpt37 = torch.load("experiments/exp037_ensemble.pt", map_location=DEVICE)
    models37 = []
    for state in ckpt37["states"]:
        m = CurveNet().to(DEVICE)
        m.load_state_dict(state)
        m.eval()
        models37.append(m)
    print(f"\nLoaded exp037: {len(models37)} models")

    with torch.no_grad():
        te_37 = torch.stack([m(te_s_g, te_l_g, te_m_g) for m in models37]).mean(0)
        ca_37 = torch.stack([m(ca_s_g, ca_l_g, ca_m_g) for m in models37]).mean(0)

    # Combined ensemble: average all models (exp037 + augmented)
    all_models = models37 + models
    with torch.no_grad():
        ca_all = torch.stack([m(ca_s_g, ca_l_g, ca_m_g) for m in all_models]).mean(0)
        te_all = torch.stack([m(te_s_g, te_l_g, te_m_g) for m in all_models]).mean(0)

    ca_y_all = ca_lv_g + ca_all
    te_y_all = te_lv_g + te_all
    print(f"Combined {len(all_models)}-model MAE: {torch.abs(te_y_all - te_yt_g).mean():.4f}")

    # Sigma calibration for combined
    best_sigma = 0.011; best_nll = 999
    for s_int in range(5, 40):
        s = s_int / 1000.0
        pmfs = truncnorm_pmf_batch(ca_y_all, torch.full_like(ca_y_all, s))
        nll, _, _ = compute_nll(pmfs, ca_yt_g)
        if nll < best_nll: best_nll = nll; best_sigma = s
    print(f"Combined sigma={best_sigma:.3f}  cal_NLL={best_nll:.3f}")

    pmfs = truncnorm_pmf_batch(te_y_all, torch.full_like(te_y_all, best_sigma))
    te_nll, te_mean, _ = compute_nll(pmfs, te_yt_g)
    print(f"Combined test NLL={te_nll:.3f}")

    # Save combined
    torch.save({
        "states": [m.state_dict() for m in all_models],
        "sigma": best_sigma, "seq_len": SEQ_LEN,
        "n_exp037": len(models37), "n_augmented": len(models),
    }, "experiments/exp038_combined.pt")

except FileNotFoundError:
    print("\nexp037 not found yet — evaluating augmented models alone")
    all_models = models
    ca_y_all = ca_y_aug
    te_y_all = te_y_aug

# Sigma calibration for augmented alone
best_sigma_aug = 0.011; best_nll_aug = 999
for s_int in range(5, 40):
    s = s_int / 1000.0
    pmfs = truncnorm_pmf_batch(ca_y_aug, torch.full_like(ca_y_aug, s))
    nll, _, _ = compute_nll(pmfs, ca_yt_g)
    if nll < best_nll_aug: best_nll_aug = nll; best_sigma_aug = s
print(f"\nAugmented sigma={best_sigma_aug:.3f}  cal_NLL={best_nll_aug:.3f}")

pmfs = truncnorm_pmf_batch(te_y_aug, torch.full_like(te_y_aug, best_sigma_aug))
te_nll_aug, _, _ = compute_nll(pmfs, te_yt_g)
print(f"Augmented test NLL={te_nll_aug:.3f}")

# Save augmented models
torch.save({
    "states": [m.state_dict() for m in models],
    "sigma": best_sigma_aug, "seq_len": SEQ_LEN,
    "seeds": SEEDS, "noise_std": NOISE_STD, "mask_rate": MASK_RATE,
}, "experiments/exp038_augmented.pt")

print(f"\nTotal time: {time.time()-t0:.1f}s")
