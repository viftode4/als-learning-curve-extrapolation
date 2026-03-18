"""EXP-053: Custom PFN trained on LCDB curves.

Instead of using the generic LC-PFN (trained on parametric priors),
train a PFN transformer directly on our 40200 LCDB training curves.

The PFN learns: given observed (anchor, error_rate) pairs,
predict the error rate 16 anchors ahead as a PMF over 1000 bins.
"""
import sys, time, math, random
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from src.data import load_train, ANCHORS, N_BINS
from src.fast_knn import compute_nll, DEVICE

t0 = time.time()

# ══════════════════════════════════════════════════════════════════════════
# DATA
# ══════════════════════════════════════════════════════════════════════════
data, learner = load_train()
ANCHORS_f = ANCHORS.astype(np.float32)
LOG_ANCHORS = np.log1p(ANCHORS_f)
LOG_ANCHORS_NORM = LOG_ANCHORS / LOG_ANCHORS[-1]  # normalize to [0, 1]

# Standard split
rng = np.random.default_rng(42)
train_idx, cal_idx, test_idx = [], [], []
for lid in range(12):
    mask = np.where(learner == lid)[0]; perm = rng.permutation(mask)
    n = len(perm); nt = int(n * 0.15)
    test_idx.extend(perm[:nt]); cal_idx.extend(perm[nt:2*nt]); train_idx.extend(perm[2*nt:])
train_idx, cal_idx, test_idx = map(np.array, [train_idx, cal_idx, test_idx])

# Precompute valid curves and their observed indices
print("Preparing training curves...")
train_curves = []
for ci in train_idx:
    curve = data[ci]
    valid = np.where(~np.isnan(curve))[0]
    if len(valid) < 17:
        continue
    train_curves.append((ci, valid, curve[valid].astype(np.float32)))
print(f"  {len(train_curves)} valid training curves")

# ══════════════════════════════════════════════════════════════════════════
# BAR DISTRIBUTION (from PFN notebook)
# ══════════════════════════════════════════════════════════════════════════
class BarDistribution(nn.Module):
    def __init__(self, borders):
        super().__init__()
        self.register_buffer('borders', borders)
        self.register_buffer('bucket_widths', borders[1:] - borders[:-1])
        self.num_bars = len(borders) - 1

    def map_to_bucket_idx(self, y):
        target_sample = torch.searchsorted(self.borders, y) - 1
        target_sample = target_sample.clamp(0, self.num_bars - 1)
        return target_sample

    def forward(self, logits, y):
        """logits: (B, num_bars), y: (B,)"""
        target_sample = self.map_to_bucket_idx(y)
        return nn.functional.cross_entropy(logits, target_sample)

    def pmf(self, logits):
        """Get PMF from logits."""
        return torch.softmax(logits, dim=-1)

# 1000 uniform bins over [0, 1]
borders = torch.linspace(0, 1, N_BINS + 1, device=DEVICE)
criterion = BarDistribution(borders).to(DEVICE)

# ══════════════════════════════════════════════════════════════════════════
# PFN TRANSFORMER
# ══════════════════════════════════════════════════════════════════════════
class LCPFN(nn.Module):
    """PFN for learning curve extrapolation.

    Input: sequence of (normalized_anchor, error_rate) pairs as context,
           plus one query anchor position.
    Output: PMF over 1000 bins for the target error rate.
    """
    def __init__(self, d_model=256, nhead=4, nhid=512, nlayers=6, num_bins=1000):
        super().__init__()
        self.d_model = d_model

        # Embed (anchor, value) pairs → d_model
        self.context_embed = nn.Sequential(
            nn.Linear(2, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model)
        )
        # Embed query anchor → d_model
        self.query_embed = nn.Sequential(
            nn.Linear(1, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model)
        )
        # Learner embedding
        self.learner_embed = nn.Embedding(12, d_model)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=nhid,
            dropout=0.1, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=nlayers)

        # Output head: d_model → num_bins
        self.decoder = nn.Linear(d_model, num_bins)

    def forward(self, context_anchors, context_values, query_anchor, learner_id):
        """
        context_anchors: (B, S) — normalized anchor positions
        context_values: (B, S) — error rate values
        query_anchor: (B, 1) — target anchor position
        learner_id: (B,) — learner type
        Returns: (B, num_bins) logits
        """
        B, S = context_anchors.shape

        # Embed context: (B, S, 2) → (B, S, d_model)
        ctx_input = torch.stack([context_anchors, context_values], dim=-1)
        ctx_emb = self.context_embed(ctx_input)

        # Embed query: (B, 1, 1) → (B, 1, d_model)
        q_emb = self.query_embed(query_anchor.unsqueeze(-1))

        # Add learner embedding to all positions
        lid_emb = self.learner_embed(learner_id).unsqueeze(1)  # (B, 1, d_model)
        ctx_emb = ctx_emb + lid_emb
        q_emb = q_emb + lid_emb

        # Concatenate: [context..., query]
        seq = torch.cat([ctx_emb, q_emb], dim=1)  # (B, S+1, d_model)

        # Attention mask: query can attend to everything, context only to context
        # Actually for PFN: all can attend to all (no causal masking needed)
        # The query token at position S aggregates info from context

        # Encode
        output = self.encoder(seq)  # (B, S+1, d_model)

        # Take query output (last position)
        query_output = output[:, -1, :]  # (B, d_model)

        # Decode to bin logits
        logits = self.decoder(query_output)  # (B, num_bins)
        return logits

# ══════════════════════════════════════════════════════════════════════════
# DATA SAMPLING
# ══════════════════════════════════════════════════════════════════════════
MAX_CONTEXT = 50  # max context points

def sample_batch(batch_size, curves_list, rng):
    """Sample a batch of (context, query, target) from training curves."""
    ctx_anchors = torch.zeros(batch_size, MAX_CONTEXT, device=DEVICE)
    ctx_values = torch.zeros(batch_size, MAX_CONTEXT, device=DEVICE)
    ctx_mask = torch.ones(batch_size, MAX_CONTEXT, dtype=torch.bool, device=DEVICE)  # True = padding
    query_anchors = torch.zeros(batch_size, device=DEVICE)
    targets = torch.zeros(batch_size, device=DEVICE)
    lids = torch.zeros(batch_size, dtype=torch.long, device=DEVICE)

    indices = rng.integers(0, len(curves_list), size=batch_size)

    for b in range(batch_size):
        ci, valid, vals = curves_list[indices[b]]
        lid = int(learner[ci])

        # Random truncation: keep between 10 and len-16 points
        max_keep = len(valid) - 16
        min_keep = min(10, max_keep)
        n_keep = rng.integers(min_keep, max_keep + 1)

        kept = valid[:n_keep]
        kept_vals = vals[:n_keep]

        # Target: 16 anchors ahead of last kept
        target_idx = kept[-1] + 16
        if target_idx >= 137 or np.isnan(data[ci, target_idx]):
            # Fallback: use the standard target
            target_idx = valid[n_keep + 16 - 1] if n_keep + 16 - 1 < len(valid) else kept[-1] + 16
            if target_idx >= 137:
                target_idx = min(kept[-1] + 16, 136)

        target_val = data[ci, target_idx]
        if np.isnan(target_val):
            # Skip problematic curves — use a different one
            # For simplicity, just use last known value
            target_val = vals[min(n_keep + 15, len(vals) - 1)]

        # Normalize anchors
        n_ctx = min(n_keep, MAX_CONTEXT)
        ctx_kept = kept[-n_ctx:]
        ctx_vals = kept_vals[-n_ctx:]

        ctx_anchors[b, :n_ctx] = torch.from_numpy(LOG_ANCHORS_NORM[ctx_kept])
        ctx_values[b, :n_ctx] = torch.from_numpy(ctx_vals)
        ctx_mask[b, :n_ctx] = False  # not padding

        query_anchors[b] = float(LOG_ANCHORS_NORM[target_idx]) if target_idx < 137 else float(LOG_ANCHORS_NORM[-1])
        targets[b] = float(target_val)
        lids[b] = lid

    return ctx_anchors, ctx_values, ctx_mask, query_anchors, targets, lids

# ══════════════════════════════════════════════════════════════════════════
# BUILD EVAL DATA
# ══════════════════════════════════════════════════════════════════════════
def build_eval_set(curve_indices):
    """Build fixed eval set (no randomness)."""
    items = []
    for ci in curve_indices:
        curve = data[ci]; valid = np.where(~np.isnan(curve))[0]
        if len(valid) < 17: continue
        lid = int(learner[ci]); vals = curve[valid].astype(np.float32)
        # Standard: keep all but last 16, predict +16 ahead
        n_keep = len(valid) - 16
        kept = valid[:n_keep]
        target_idx = kept[-1] + 16
        if target_idx >= 137 or np.isnan(curve[target_idx]): continue
        target_val = curve[target_idx]

        n_ctx = min(n_keep, MAX_CONTEXT)
        ctx_anc = LOG_ANCHORS_NORM[kept[-n_ctx:]]
        ctx_val = vals[-n_ctx:] if n_keep <= MAX_CONTEXT else vals[n_keep-MAX_CONTEXT:n_keep]

        items.append((ctx_anc, ctx_val, LOG_ANCHORS_NORM[target_idx], target_val, lid))

    # Pad and stack
    B = len(items)
    ctx_a = np.zeros((B, MAX_CONTEXT), np.float32)
    ctx_v = np.zeros((B, MAX_CONTEXT), np.float32)
    ctx_m = np.ones((B, MAX_CONTEXT), dtype=bool)
    q_a = np.zeros(B, np.float32)
    tgt = np.zeros(B, np.float32)
    lid_a = np.zeros(B, np.int64)

    for i, (ca, cv, qa, tv, lid) in enumerate(items):
        n = len(ca)
        ctx_a[i, :n] = ca
        ctx_v[i, :n] = cv
        ctx_m[i, :n] = False
        q_a[i] = qa
        tgt[i] = tv
        lid_a[i] = lid

    return (torch.from_numpy(ctx_a).to(DEVICE),
            torch.from_numpy(ctx_v).to(DEVICE),
            torch.from_numpy(ctx_m).to(DEVICE),
            torch.from_numpy(q_a).to(DEVICE),
            torch.from_numpy(tgt).to(DEVICE),
            torch.from_numpy(lid_a).to(DEVICE))

print("Building eval sets...")
cal_data = build_eval_set(cal_idx)
test_data = build_eval_set(test_idx)
print(f"  Cal: {len(cal_data[0])}, Test: {len(test_data[0])}")

# ══════════════════════════════════════════════════════════════════════════
# TRAINING
# ══════════════════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print("Training Custom LC-PFN")
print(f"{'='*60}")

# Model config — keep it small enough for 6GB GPU
model = LCPFN(d_model=256, nhead=4, nhid=512, nlayers=6, num_bins=N_BINS).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f"  Parameters: {n_params:,}")

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
batch_size = 256
n_steps = 3000
warmup = 100

scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=5e-4, total_steps=n_steps, pct_start=warmup/n_steps
)

train_rng = np.random.default_rng(42)
best_cal_nll = 999
best_state = None
no_imp = 0

for step in range(n_steps):
    model.train()
    ctx_a, ctx_v, ctx_m, q_a, targets, lids = sample_batch(batch_size, train_curves, train_rng)

    # Forward pass — need to handle padding via src_key_padding_mask
    # But our transformer uses batch_first=True, so we pass the mask
    logits = model(ctx_a, ctx_v, q_a, lids)
    loss = criterion(logits, targets)

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    scheduler.step()

    if (step + 1) % 100 == 0 or step == 0:
        model.eval()
        with torch.no_grad():
            # Evaluate on cal set in chunks
            cal_ctx_a, cal_ctx_v, cal_ctx_m, cal_q_a, cal_tgt, cal_lids = cal_data
            n_cal = len(cal_tgt)
            all_pmfs = []
            for i in range(0, n_cal, 1024):
                j = min(i + 1024, n_cal)
                logits = model(cal_ctx_a[i:j], cal_ctx_v[i:j], cal_q_a[i:j], cal_lids[i:j])
                all_pmfs.append(criterion.pmf(logits))
            cal_pmfs = torch.cat(all_pmfs, dim=0)
            cal_nll, cal_mean, _ = compute_nll(cal_pmfs, cal_tgt)

        if cal_nll < best_cal_nll:
            best_cal_nll = cal_nll
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_imp = 0
            marker = " *"
        else:
            no_imp += 1
            marker = ""

        print(f"  Step {step+1:4d}: loss={loss.item():.3f}  cal_NLL={cal_nll:.3f}  cal_mean={cal_mean:.3f}"
              f"  lr={scheduler.get_last_lr()[0]:.6f}{marker}")

        if no_imp >= 10:
            print(f"  Early stopping at step {step+1}")
            break

# Load best model
model.load_state_dict(best_state)
model.eval()

# ══════════════════════════════════════════════════════════════════════════
# TEST EVALUATION
# ══════════════════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print("Test Evaluation")
print(f"{'='*60}")

with torch.no_grad():
    te_ctx_a, te_ctx_v, te_ctx_m, te_q_a, te_tgt, te_lids = test_data
    n_te = len(te_tgt)
    all_pmfs = []
    for i in range(0, n_te, 1024):
        j = min(i + 1024, n_te)
        logits = model(te_ctx_a[i:j], te_ctx_v[i:j], te_q_a[i:j], te_lids[i:j])
        all_pmfs.append(criterion.pmf(logits))
    te_pmfs = torch.cat(all_pmfs, dim=0)
    te_nll, te_mean, _ = compute_nll(te_pmfs, te_tgt)

    # Also compute point prediction (mean of PMF)
    bin_centers = (borders[:-1] + borders[1:]) / 2
    te_pred_mean = (te_pmfs * bin_centers.unsqueeze(0)).sum(1)
    te_mae = torch.abs(te_pred_mean - te_tgt).mean().item()

print(f"  Custom LC-PFN standalone:")
print(f"    MAE={te_mae:.4f}  median_NLL={te_nll:.3f}  mean_NLL={te_mean:.3f}")
print(f"    (Generic LC-PFN was: NLL=5.77)")

# ══════════════════════════════════════════════════════════════════════════
# ENSEMBLE WITH CNN
# ══════════════════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print("Ensemble with CNN (exp037)")
print(f"{'='*60}")

# Load CNN ensemble
from experiments.exp051_heavy_tail_pmf import ResBlock, CurveNet
from src.fast_knn import truncnorm_pmf_batch, BIN_EDGES_T

ckpt = torch.load("experiments/exp037_ensemble.pt", map_location=DEVICE)
cnn_models = []
for state in ckpt["states"]:
    m = CurveNet().to(DEVICE); m.load_state_dict(state); m.eval()
    cnn_models.append(m)

# Build CNN-compatible test data
SEQ_LEN = 50
def build_cnn_examples(curve_indices):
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

te_s, te_m, te_lv, te_td = build_cnn_examples(test_idx)
def to_gpu(*a): return [torch.from_numpy(x).to(DEVICE) for x in a]
te_s_g, te_m_g, te_lv_g = to_gpu(te_s, te_m, te_lv)
te_l_g = te_m_g[:,0].long()
te_yt_g = te_lv_g + torch.from_numpy(te_td).to(DEVICE)

with torch.no_grad():
    cnn_delta = torch.stack([m(te_s_g, te_l_g, te_m_g) for m in cnn_models]).mean(0)
    cnn_mu = te_lv_g + cnn_delta
    cnn_pmfs = truncnorm_pmf_batch(cnn_mu, torch.full_like(cnn_mu, 0.011))

cnn_nll, cnn_mean, _ = compute_nll(cnn_pmfs, te_yt_g)
print(f"  CNN ensemble standalone: median_NLL={cnn_nll:.3f}")

# Geometric mean ensemble sweep
print("\n  Sweeping geometric mean α (CNN weight)...")
for alpha in [0.99, 0.98, 0.97, 0.95, 0.93, 0.90, 0.85, 0.80]:
    log_ens = alpha * torch.log(cnn_pmfs) + (1 - alpha) * torch.log(te_pmfs)
    ens_pmf = torch.exp(log_ens - log_ens.max(dim=1, keepdim=True)[0])
    ens_pmf = ens_pmf / ens_pmf.sum(dim=1, keepdim=True)
    nll, mn, _ = compute_nll(ens_pmf, te_yt_g)
    delta = nll - cnn_nll
    print(f"    α={alpha:.2f}: NLL={nll:.3f} ({delta:+.3f})  mean={mn:.3f}")

# Save model
torch.save({
    "state": best_state,
    "cal_nll": best_cal_nll,
    "d_model": 256, "nhead": 4, "nhid": 512, "nlayers": 6,
}, "experiments/exp053_custom_pfn.pt")
print(f"\nSaved experiments/exp053_custom_pfn.pt")
print(f"Total time: {time.time()-t0:.1f}s")
