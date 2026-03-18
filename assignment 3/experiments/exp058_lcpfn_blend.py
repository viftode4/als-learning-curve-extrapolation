"""EXP-058: Pretrained LC-PFN + Best CNN Ensemble Blend.

Use the pretrained LC-PFN (strong learning curve priors) with exp055 CNN ensemble.
Extract native BarDistribution PMF, remap to uniform bins, geometric mean blend.
"""
import sys, time
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
import lcpfn

from src.data import load_train, load_eval, get_observed, ANCHORS, N_BINS
from src.fast_knn import truncnorm_pmf_batch, DEVICE

t0 = time.time()
print(f"Device: {DEVICE}")

SEQ_LEN = 50
ANCHORS_f = ANCHORS.astype(np.float32)
LOG_ANCHORS = np.log1p(ANCHORS).astype(np.float32)


# ── CNN architecture (must match exp055) ─────────────────────────────────
class ResBlock(nn.Module):
    def __init__(self, ch, k=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, k, padding=k // 2), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.Conv1d(ch, ch, k, padding=k // 2), nn.BatchNorm1d(ch),
        )
    def forward(self, x):
        return torch.relu(self.net(x) + x)

class CurveNet(nn.Module):
    def __init__(self, n_learners=12, emb_dim=16, ch=64):
        super().__init__()
        self.emb = nn.Embedding(n_learners, emb_dim)
        self.stem = nn.Sequential(nn.Conv1d(1, ch, 5, padding=2), nn.BatchNorm1d(ch), nn.ReLU())
        self.body = nn.Sequential(ResBlock(ch), ResBlock(ch), ResBlock(ch), ResBlock(ch))
        self.pool = nn.AdaptiveAvgPool1d(8)
        head_in = ch * 8 + emb_dim + 2
        self.head = nn.Sequential(
            nn.Linear(head_in, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.05),
            nn.Linear(128, 1),
        )
    def forward(self, seq, lid, meta):
        x = self.stem(seq.unsqueeze(1))
        x = self.body(x)
        x = self.pool(x).flatten(1)
        return self.head(torch.cat([x, self.emb(lid), meta[:, 1:]], 1)).squeeze(1)


# ── Load best CNN ensemble (exp055) ──────────────────────────────────────
ckpt = torch.load("experiments/exp055_weights.pt", map_location=DEVICE)
sigma = ckpt["cnn_sigma"]
cnn_models = []
for state in ckpt["cnn_states"]:
    m = CurveNet().to(DEVICE)
    m.load_state_dict(state)
    m.eval()
    cnn_models.append(m)
print(f"CNN: {len(cnn_models)} models, σ={sigma:.4f}")

# ── Load pretrained LC-PFN ───────────────────────────────────────────────
print("Loading pretrained LC-PFN...")
lcpfn_model = lcpfn.LCPFN("EMSIZE512_NLAYERS12_NBUCKETS1000")
lcpfn_model.model = lcpfn_model.model.to(DEVICE)
lcpfn_model.model.eval()

# Extract BarDistribution borders
criterion = lcpfn_model.model.criterion
lcpfn_borders = criterion.borders.cpu().numpy()
print(f"LCPFN borders: [{lcpfn_borders[0]:.4f}, {lcpfn_borders[-1]:.4f}], {len(lcpfn_borders)} edges")


def remap_lcpfn_pmf(lcpfn_pmf_np, lcpfn_borders_np):
    """Remap LCPFN's non-uniform PMF to 1000 uniform [0,1] bins, then flip for error rate."""
    cdf = np.concatenate([[0.0], np.cumsum(lcpfn_pmf_np)])
    uniform_edges = np.linspace(0.0, 1.0, N_BINS + 1)
    uniform_cdf = np.interp(uniform_edges, lcpfn_borders_np, cdf)
    pmf = np.diff(uniform_cdf)
    pmf = np.clip(pmf, 1e-10, None)
    pmf /= pmf.sum()
    # Flip: accuracy → error rate
    return pmf[::-1].copy()


def predict_lcpfn(obs_idx, obs_vals, target_idx):
    """Get pretrained LC-PFN PMF for one curve."""
    acc = np.clip(1.0 - obs_vals, 1e-6, 1.0 - 1e-6).astype(np.float32)
    x_tr = torch.from_numpy(
        (LOG_ANCHORS[obs_idx] / LOG_ANCHORS[136]).reshape(-1, 1)
    ).to(DEVICE)
    y_tr = torch.from_numpy(acc.reshape(-1, 1)).to(DEVICE)
    x_te = torch.tensor(
        [[LOG_ANCHORS[target_idx] / LOG_ANCHORS[136]]],
        dtype=torch.float32, device=DEVICE
    )
    with torch.no_grad():
        logits = lcpfn_model(x_train=x_tr, y_train=y_tr, x_test=x_te)
    pmf = torch.softmax(logits.squeeze(), dim=-1).cpu().numpy()
    return remap_lcpfn_pmf(pmf, lcpfn_borders)


def predict_cnn(vals, obs_idx, lid):
    """Get CNN ensemble PMF for one curve."""
    n = len(vals)
    raw = (vals[-SEQ_LEN:] if n >= SEQ_LEN
           else np.concatenate([np.full(SEQ_LEN - n, vals[0], np.float32), vals]))
    seq = torch.from_numpy(raw).unsqueeze(0).to(DEVICE)
    meta = torch.tensor(
        [[lid, min(n, 50) / 50.0, float(ANCHORS_f[obs_idx[-1]]) / 10000.0]],
        device=DEVICE
    )
    lid_t = torch.tensor([lid], dtype=torch.long, device=DEVICE)
    lv = torch.tensor([float(raw[-1])], device=DEVICE)
    with torch.no_grad():
        delta = torch.stack([m(seq, lid_t, meta) for m in cnn_models]).mean(0)
    return truncnorm_pmf_batch(lv + delta, torch.full_like(lv, sigma))[0].cpu().numpy()


# ── Evaluate on cal set ──────────────────────────────────────────────────
print("\n" + "=" * 60)
print("Evaluating on calibration set")
print("=" * 60)

data, learner_ids = load_train()
rng = np.random.default_rng(42)
train_idx, cal_idx = [], []
for lid in range(12):
    mask = np.where(learner_ids == lid)[0]
    perm = rng.permutation(mask)
    nc = int(len(perm) * 0.10)
    cal_idx.extend(perm[:nc])
    train_idx.extend(perm[nc:])
cal_idx = np.array(cal_idx)

cnn_pmfs, lcpfn_pmfs, targets = [], [], []
n_skip = 0
for i, ci in enumerate(cal_idx):
    curve = data[ci]
    obs_idx, obs_vals = get_observed(curve)
    if len(obs_idx) < 17:
        n_skip += 1
        continue
    kept_idx = obs_idx[:-16]
    kept_vals = obs_vals[:-16]
    target_anchor = kept_idx[-1] + 16
    if target_anchor >= 137 or np.isnan(curve[target_anchor]):
        n_skip += 1
        continue
    target_val = curve[target_anchor]
    lid = int(learner_ids[ci])

    cnn_pmfs.append(predict_cnn(kept_vals.astype(np.float32), kept_idx, lid))
    lcpfn_pmfs.append(predict_lcpfn(kept_idx, kept_vals, target_anchor))
    targets.append(target_val)

    if (i + 1) % 500 == 0:
        print(f"  [{i+1}/{len(cal_idx)}] ({time.time()-t0:.0f}s)")

cnn_pmfs = np.array(cnn_pmfs)
lcpfn_pmfs = np.array(lcpfn_pmfs)
targets = np.array(targets, dtype=np.float32)
print(f"Cal samples: {len(targets)}, skipped: {n_skip}")


def median_nll(pmfs, tgts):
    bin_idx = np.clip((tgts * N_BINS).astype(int), 0, N_BINS - 1)
    probs = pmfs[np.arange(len(tgts)), bin_idx]
    nlls = -np.log(np.clip(probs, 1e-30, None))
    return np.median(nlls), np.mean(nlls)


cnn_med, cnn_mean = median_nll(cnn_pmfs, targets)
lcpfn_med, lcpfn_mean = median_nll(lcpfn_pmfs, targets)
print(f"\nStandalone NLL:")
print(f"  CNN:   median={cnn_med:.4f}  mean={cnn_mean:.4f}")
print(f"  LCPFN: median={lcpfn_med:.4f}  mean={lcpfn_mean:.4f}")

# ── Alpha sweep ──────────────────────────────────────────────────────────
print(f"\nAlpha sweep (cal set):")
alphas = [1.0, 0.98, 0.95, 0.93, 0.90, 0.85, 0.80, 0.75, 0.70, 0.65, 0.60]
best_alpha, best_nll = 1.0, 999

for alpha in alphas:
    if alpha == 1.0:
        ens = cnn_pmfs
    else:
        log_ens = alpha * np.log(cnn_pmfs + 1e-30) + (1 - alpha) * np.log(lcpfn_pmfs + 1e-30)
        ens = np.exp(log_ens - log_ens.max(axis=1, keepdims=True))
        ens /= ens.sum(axis=1, keepdims=True)
    med, _ = median_nll(ens, targets)
    tag = " *" if med < best_nll else ""
    print(f"  α={alpha:.2f}: {med:.4f}{tag}")
    if med < best_nll:
        best_nll = med
        best_alpha = alpha

print(f"\nBest blend: α={best_alpha:.2f}, cal NLL={best_nll:.4f} (Δ={best_nll - cnn_med:+.4f})")

# ── Per-learner breakdown ────────────────────────────────────────────────
print(f"\nPer-learner breakdown (best α={best_alpha:.2f}):")
learner_for_cal = []
for ci in cal_idx:
    curve = data[ci]
    obs_idx, obs_vals = get_observed(curve)
    if len(obs_idx) < 17:
        continue
    kept_idx = obs_idx[:-16]
    target_anchor = kept_idx[-1] + 16
    if target_anchor >= 137 or np.isnan(curve[target_anchor]):
        continue
    learner_for_cal.append(int(learner_ids[ci]))
learner_for_cal = np.array(learner_for_cal)

if best_alpha < 1.0:
    log_ens = best_alpha * np.log(cnn_pmfs + 1e-30) + (1 - best_alpha) * np.log(lcpfn_pmfs + 1e-30)
    best_ens = np.exp(log_ens - log_ens.max(axis=1, keepdims=True))
    best_ens /= best_ens.sum(axis=1, keepdims=True)
else:
    best_ens = cnn_pmfs

bin_idx = np.clip((targets * N_BINS).astype(int), 0, N_BINS - 1)
cnn_nlls = -np.log(np.clip(cnn_pmfs[np.arange(len(targets)), bin_idx], 1e-30, None))
ens_nlls = -np.log(np.clip(best_ens[np.arange(len(targets)), bin_idx], 1e-30, None))

print(f"  {'Learner':>8}  {'N':>5}  {'CNN':>7}  {'Blend':>7}  {'Δ':>7}")
for lid in range(12):
    mask = learner_for_cal == lid
    if mask.sum() == 0:
        continue
    c_med = np.median(cnn_nlls[mask])
    e_med = np.median(ens_nlls[mask])
    print(f"  {lid:>8}  {mask.sum():>5}  {c_med:>7.3f}  {e_med:>7.3f}  {e_med-c_med:>+7.3f}")

print(f"\nTotal time: {time.time()-t0:.1f}s")
