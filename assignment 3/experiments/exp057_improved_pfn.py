"""EXP-057: Improved Custom PFN for Learning Curve Extrapolation.

Fixes over exp053:
1. Non-uniform bin edges (equal probability under prior, not equal width)
2. Synthetic curve augmentation via parametric prior (infinite diversity)
3. Proper PFN attention mask
4. Padding mask for variable-length context
5. Larger model (384d, 6 heads, pre-norm)
6. Multi-horizon auxiliary loss (+4/+8/+12/+16)
"""
import sys, time, math
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from scipy.optimize import curve_fit
from src.data import load_train, ANCHORS, N_BINS
from src.fast_knn import compute_nll, DEVICE

t0 = time.time()
print(f"Device: {DEVICE}")

# ══════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════
MAX_CONTEXT = 50
ANCHORS_f = ANCHORS.astype(np.float32)
LOG_ANCHORS = np.log1p(ANCHORS_f)
LOG_ANCHORS_NORM = LOG_ANCHORS / LOG_ANCHORS[-1]

# Model config — fits in 6GB
D_MODEL = 256
NHEAD = 4
NHID = 512
NLAYERS = 6
DROPOUT = 0.15
N_INTERNAL_BINS = 1000  # non-uniform bins for training
BATCH_SIZE = 128
N_STEPS = 10000
EVAL_EVERY = 200
PATIENCE = 20
P_SYNTHETIC = 0.5  # probability of using synthetic curve

# ══════════════════════════════════════════════════════════════════════════
# DATA
# ══════════════════════════════════════════════════════════════════════════
data, learner = load_train()
print(f"Loaded {len(data)} training curves")

# 90/10 split (matching kaggle_exp054)
rng = np.random.default_rng(42)
train_idx, cal_idx = [], []
for lid in range(12):
    mask = np.where(learner == lid)[0]; perm = rng.permutation(mask)
    n = len(perm); nc = int(n * 0.10)
    cal_idx.extend(perm[:nc]); train_idx.extend(perm[nc:])
train_idx, cal_idx = np.array(train_idx), np.array(cal_idx)
print(f"  Train: {len(train_idx)}, Cal: {len(cal_idx)}")

# Precompute valid training curves
train_curves = []
for ci in train_idx:
    curve = data[ci]; valid = np.where(~np.isnan(curve))[0]
    if len(valid) < 17:
        continue
    train_curves.append((ci, valid, curve[valid].astype(np.float32)))
print(f"  {len(train_curves)} valid training curves")

# ══════════════════════════════════════════════════════════════════════════
# STEP 1: Non-uniform bin edges
# ══════════════════════════════════════════════════════════════════════════
print("\nComputing non-uniform bin edges...")
all_targets = []
for ci in train_idx:
    curve = data[ci]; valid = np.where(~np.isnan(curve))[0]
    for j in range(len(valid)):
        ti = valid[j] + 16
        if ti < 137 and not np.isnan(curve[ti]):
            all_targets.append(float(curve[ti]))
all_targets = np.array(all_targets, dtype=np.float32)
print(f"  Collected {len(all_targets)} target values")
print(f"  Target distribution: min={all_targets.min():.4f}, max={all_targets.max():.4f}, "
      f"median={np.median(all_targets):.4f}, mean={all_targets.mean():.4f}")

# Compute bin edges with equal probability mass
all_targets_sorted = np.sort(all_targets)
# Trim to exact multiple of N_INTERNAL_BINS
n_trim = len(all_targets_sorted) - (len(all_targets_sorted) % N_INTERNAL_BINS)
all_targets_sorted = all_targets_sorted[:n_trim]
ys_per_bin = n_trim // N_INTERNAL_BINS

# Bin edges: midpoints between adjacent bins + endpoints
inner_edges = (all_targets_sorted[ys_per_bin-1::ys_per_bin][:-1] +
               all_targets_sorted[ys_per_bin::ys_per_bin]) / 2.0
nonuniform_borders = np.concatenate([[0.0], inner_edges, [1.0]]).astype(np.float32)
nonuniform_borders_t = torch.from_numpy(nonuniform_borders).to(DEVICE)
print(f"  Non-uniform borders: {len(nonuniform_borders)} edges, "
      f"range [{nonuniform_borders[0]:.4f}, {nonuniform_borders[-1]:.4f}]")
print(f"  Smallest bin width: {np.diff(nonuniform_borders).min():.6f}, "
      f"largest: {np.diff(nonuniform_borders).max():.6f}")

# ══════════════════════════════════════════════════════════════════════════
# STEP 2: CDF remapping (non-uniform → uniform 1000 bins)
# ══════════════════════════════════════════════════════════════════════════
uniform_edges = torch.linspace(0, 1, N_BINS + 1, device=DEVICE)

def remap_to_uniform(pmf_nonuniform, borders_t, n_uniform=N_BINS):
    """Remap PMF over non-uniform bins to PMF over uniform [0,1] bins.

    pmf_nonuniform: (B, N_INTERNAL_BINS) on GPU
    borders_t: (N_INTERNAL_BINS+1,) non-uniform bin edges on GPU
    Returns: (B, n_uniform) PMF over uniform bins
    """
    # Build CDF at non-uniform edges: (B, N+1)
    cdf = torch.cumsum(pmf_nonuniform, dim=-1)
    cdf = torch.cat([torch.zeros(cdf.shape[0], 1, device=cdf.device), cdf], dim=-1)

    # Interpolate CDF at uniform edges
    # For each uniform edge, find which non-uniform bin it falls in
    # borders_t is sorted, so use searchsorted
    u_edges = uniform_edges  # (n_uniform+1,)

    # For each uniform edge, find index in borders_t
    idx = torch.searchsorted(borders_t, u_edges).clamp(1, len(borders_t) - 1)  # (n_uniform+1,)

    # Linear interpolation within each non-uniform bin
    left_border = borders_t[idx - 1]  # (n_uniform+1,)
    right_border = borders_t[idx]     # (n_uniform+1,)
    width = (right_border - left_border).clamp(min=1e-10)
    frac = (u_edges - left_border) / width  # (n_uniform+1,)
    frac = frac.clamp(0, 1)

    # Interpolate CDF
    cdf_left = cdf[:, idx - 1]   # (B, n_uniform+1)
    cdf_right = cdf[:, idx]      # (B, n_uniform+1)
    uniform_cdf = cdf_left + frac.unsqueeze(0) * (cdf_right - cdf_left)  # (B, n_uniform+1)

    # Diff to get PMF
    uniform_pmf = torch.diff(uniform_cdf, dim=-1)  # (B, n_uniform)
    uniform_pmf = uniform_pmf.clamp(min=1e-10)
    uniform_pmf = uniform_pmf / uniform_pmf.sum(dim=-1, keepdim=True)
    return uniform_pmf

# ══════════════════════════════════════════════════════════════════════════
# STEP 3: Parametric curve fitting for synthetic prior
# ══════════════════════════════════════════════════════════════════════════
print("\nFitting parametric curves for synthetic prior...")
import os, pickle

def power_law(n, a, b, c):
    return a * np.power(n, -b) + c

FITS_CACHE = "experiments/exp057_fits_cache.pkl"
if os.path.exists(FITS_CACHE):
    print("  Loading cached fits...")
    with open(FITS_CACHE, "rb") as f:
        fitted_params = pickle.load(f)
    for lid in range(12):
        if fitted_params[lid] is not None:
            print(f"    L{lid:02d}: {len(fitted_params[lid])} fits")
else:
    fitted_params = {lid: [] for lid in range(12)}
    n_fit_success = 0
    n_fit_fail = 0
    for ci, valid, vals in train_curves:
        lid = int(learner[ci])
        anchors_valid = ANCHORS_f[valid]
        try:
            popt, _ = curve_fit(power_law, anchors_valid, vals,
                               p0=[0.5, 0.3, vals[-1]],
                               bounds=([0, 0, 0], [2.0, 2.0, 1.0]),
                               maxfev=500)
            fitted_params[lid].append(popt)
            n_fit_success += 1
        except (RuntimeError, ValueError):
            n_fit_fail += 1
    for lid in range(12):
        fitted_params[lid] = np.array(fitted_params[lid]) if fitted_params[lid] else None
    with open(FITS_CACHE, "wb") as f:
        pickle.dump(fitted_params, f)
    print(f"  Fit success: {n_fit_success}, fail: {n_fit_fail}")
    for lid in range(12):
        if fitted_params[lid] is not None:
            p = fitted_params[lid]
            print(f"    L{lid:02d}: {len(p)} fits, a={p[:,0].mean():.3f}±{p[:,0].std():.3f}, "
                  f"b={p[:,1].mean():.3f}±{p[:,1].std():.3f}, c={p[:,2].mean():.3f}±{p[:,2].std():.3f}")

# Precompute NaN pattern statistics per learner
nan_patterns = {lid: [] for lid in range(12)}
for ci, valid, vals in train_curves:
    lid = int(learner[ci])
    nan_patterns[lid].append(len(valid))

def generate_synthetic_curve(rng, lid):
    """Generate a synthetic learning curve for a given learner type."""
    params = fitted_params[lid]
    if params is None or len(params) < 5:
        return None

    # Sample params: pick random real curve's params, add noise
    idx = rng.integers(0, len(params))
    a, b, c = params[idx]

    # Perturb
    a = max(0.01, a + rng.normal(0, 0.05))
    b = max(0.01, b + rng.normal(0, 0.05))
    c = np.clip(c + rng.normal(0, 0.02), 0, 0.95)

    # Generate curve at all anchors
    curve = power_law(ANCHORS_f, a, b, c)
    curve = np.clip(curve, 0, 1).astype(np.float32)

    # Add small noise
    curve += rng.normal(0, 0.005, size=curve.shape).astype(np.float32)
    curve = np.clip(curve, 0, 1)

    # Random number of observed anchors (matching real data distribution)
    n_obs = rng.choice(nan_patterns[lid])
    n_obs = min(n_obs, 137)

    # Observed anchors: first n_obs (simplification — real data has irregular patterns)
    valid = np.arange(n_obs)
    vals = curve[valid]

    return valid, vals, lid

# ══════════════════════════════════════════════════════════════════════════
# STEP 4: BarDistribution with non-uniform borders
# ══════════════════════════════════════════════════════════════════════════
class BarDistribution(nn.Module):
    def __init__(self, borders):
        super().__init__()
        self.register_buffer('borders', borders)
        self.register_buffer('bucket_widths', borders[1:] - borders[:-1])
        self.num_bars = len(borders) - 1

    def map_to_bucket_idx(self, y):
        target = torch.searchsorted(self.borders, y) - 1
        target = target.clamp(0, self.num_bars - 1)
        return target

    def forward(self, logits, y):
        target = self.map_to_bucket_idx(y)
        return nn.functional.cross_entropy(logits, target)

    def pmf(self, logits):
        return torch.softmax(logits, dim=-1)

criterion = BarDistribution(nonuniform_borders_t).to(DEVICE)

# ══════════════════════════════════════════════════════════════════════════
# STEP 5: Improved LCPFN model
# ══════════════════════════════════════════════════════════════════════════
class ImprovedLCPFN(nn.Module):
    def __init__(self, d_model=D_MODEL, nhead=NHEAD, nhid=NHID, nlayers=NLAYERS,
                 num_bins=N_INTERNAL_BINS, dropout=DROPOUT):
        super().__init__()
        self.d_model = d_model

        # Embed (anchor, value) pairs → d_model
        self.context_embed = nn.Sequential(
            nn.Linear(2, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, d_model))

        # Embed query anchor → d_model
        self.query_embed = nn.Sequential(
            nn.Linear(1, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, d_model))

        # Learner embedding
        self.learner_embed = nn.Embedding(12, d_model)

        # Pre-norm transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=nhid,
            dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=nlayers)

        # Output head
        self.decoder = nn.Sequential(
            nn.LayerNorm(d_model), nn.Linear(d_model, num_bins))

    def forward(self, ctx_a, ctx_v, q_a, lid, ctx_mask=None):
        """
        ctx_a: (B, S) normalized anchor positions
        ctx_v: (B, S) error rate values
        q_a: (B, 1) or (B,) query anchor
        lid: (B,) learner ID
        ctx_mask: (B, S) bool, True = padding position
        Returns: (B, num_bins) logits
        """
        B, S = ctx_a.shape

        # Embed context
        ctx_input = torch.stack([ctx_a, ctx_v], dim=-1)  # (B, S, 2)
        ctx_emb = self.context_embed(ctx_input)  # (B, S, d_model)

        # Embed query
        if q_a.dim() == 1:
            q_a = q_a.unsqueeze(-1)
        if q_a.dim() == 2 and q_a.shape[-1] == 1:
            q_emb = self.query_embed(q_a).unsqueeze(1) if q_a.dim() == 2 else self.query_embed(q_a)
        else:
            q_emb = self.query_embed(q_a.unsqueeze(-1)).unsqueeze(1)
        # q_emb: (B, 1, d_model)
        if q_emb.dim() == 2:
            q_emb = q_emb.unsqueeze(1)

        # Add learner embedding
        lid_emb = self.learner_embed(lid).unsqueeze(1)  # (B, 1, d_model)
        ctx_emb = ctx_emb + lid_emb
        q_emb = q_emb + lid_emb

        # Concatenate: [context..., query]
        seq = torch.cat([ctx_emb, q_emb], dim=1)  # (B, S+1, d_model)

        # PFN attention mask: context cannot see query
        # (S+1, S+1) mask: mask[i, S] = -inf for i < S
        attn_mask = torch.zeros(S + 1, S + 1, device=seq.device)
        attn_mask[:S, S] = float('-inf')  # context cannot attend to query

        # Padding mask: (B, S+1), True = ignore
        if ctx_mask is not None:
            pad_mask = torch.cat([ctx_mask,
                                  torch.zeros(B, 1, dtype=torch.bool, device=seq.device)], dim=1)
        else:
            pad_mask = None

        # Encode
        output = self.encoder(seq, mask=attn_mask, src_key_padding_mask=pad_mask)

        # Take query output (last position)
        query_out = output[:, -1, :]  # (B, d_model)
        return self.decoder(query_out)  # (B, num_bins)

# ══════════════════════════════════════════════════════════════════════════
# STEP 6: Batch sampling with synthetic augmentation + multi-horizon
# ══════════════════════════════════════════════════════════════════════════
HORIZONS = [4, 8, 12, 16]
HORIZON_WEIGHTS = [0.1, 0.1, 0.1, 0.7]

def sample_batch(batch_size, curves_list, brng, use_synthetic=True):
    """Sample batch with optional synthetic augmentation."""
    ctx_a = torch.zeros(batch_size, MAX_CONTEXT, device=DEVICE)
    ctx_v = torch.zeros(batch_size, MAX_CONTEXT, device=DEVICE)
    ctx_mask = torch.ones(batch_size, MAX_CONTEXT, dtype=torch.bool, device=DEVICE)
    q_a = torch.zeros(batch_size, 1, device=DEVICE)
    targets = torch.zeros(batch_size, device=DEVICE)
    lids = torch.zeros(batch_size, dtype=torch.long, device=DEVICE)

    for b in range(batch_size):
        # Decide: real or synthetic curve
        use_synth = use_synthetic and brng.random() < P_SYNTHETIC

        if use_synth:
            # Try synthetic curve
            synth_lid = brng.integers(0, 12)
            result = generate_synthetic_curve(brng, synth_lid)
            if result is not None:
                valid, vals, lid = result
                if len(valid) >= 17:
                    _fill_sample(b, valid, vals, lid, brng,
                                ctx_a, ctx_v, ctx_mask, q_a, targets, lids, data_array=None)
                    continue

        # Fall back to real curve
        idx = brng.integers(0, len(curves_list))
        ci, valid, vals = curves_list[idx]
        lid = int(learner[ci])
        _fill_sample(b, valid, vals, lid, brng,
                    ctx_a, ctx_v, ctx_mask, q_a, targets, lids, data_array=data, ci=ci)

    return ctx_a, ctx_v, ctx_mask, q_a, targets, lids

def _fill_sample(b, valid, vals, lid, brng,
                 ctx_a, ctx_v, ctx_mask, q_a, targets, lids,
                 data_array=None, ci=None):
    """Fill one sample in the batch arrays."""
    max_keep = len(valid) - 16
    min_keep = min(10, max_keep)
    if max_keep < min_keep:
        max_keep = min_keep
    n_keep = brng.integers(min_keep, max_keep + 1)

    kept = valid[:n_keep]

    # Pick a random horizon for auxiliary loss diversity
    horizon = brng.choice(HORIZONS, p=HORIZON_WEIGHTS)
    target_idx = kept[-1] + horizon

    # Validate target
    if data_array is not None and ci is not None:
        if target_idx >= 137 or np.isnan(data_array[ci, target_idx]):
            target_idx = kept[-1] + 16
            if target_idx >= 137 or np.isnan(data_array[ci, target_idx]):
                targets[b] = float(vals[-1])
                q_a[b, 0] = float(LOG_ANCHORS_NORM[min(kept[-1] + 16, 136)])
                lids[b] = lid
                n_ctx = min(n_keep, MAX_CONTEXT)
                ctx_a[b, :n_ctx] = torch.from_numpy(LOG_ANCHORS_NORM[kept[-n_ctx:]].copy())
                ctx_v[b, :n_ctx] = torch.from_numpy(vals[:n_keep][-n_ctx:].copy())
                ctx_mask[b, :n_ctx] = False
                return
        targets[b] = float(data_array[ci, target_idx])
    else:
        # Synthetic curve
        if target_idx >= len(vals):
            target_idx = min(kept[-1] + 16, len(vals) - 1)
        targets[b] = float(vals[target_idx])

    q_a[b, 0] = float(LOG_ANCHORS_NORM[min(target_idx, 136)])
    lids[b] = lid

    n_ctx = min(n_keep, MAX_CONTEXT)
    ctx_a[b, :n_ctx] = torch.from_numpy(LOG_ANCHORS_NORM[kept[-n_ctx:]].copy())
    ctx_v[b, :n_ctx] = torch.from_numpy(vals[:n_keep][-n_ctx:].copy())
    ctx_mask[b, :n_ctx] = False

# ══════════════════════════════════════════════════════════════════════════
# STEP 7: Build eval set
# ══════════════════════════════════════════════════════════════════════════
def build_eval_set(curve_indices):
    """Build fixed eval set (no randomness)."""
    items = []
    for ci in curve_indices:
        curve = data[ci]; valid = np.where(~np.isnan(curve))[0]
        if len(valid) < 17: continue
        lid = int(learner[ci]); vals = curve[valid].astype(np.float32)
        n_keep = len(valid) - 16
        kept = valid[:n_keep]
        target_idx = kept[-1] + 16
        if target_idx >= 137 or np.isnan(curve[target_idx]): continue

        n_ctx = min(n_keep, MAX_CONTEXT)
        ctx_anc = LOG_ANCHORS_NORM[kept[-n_ctx:]]
        ctx_val = vals[:n_keep][-n_ctx:]

        items.append((ctx_anc, ctx_val, LOG_ANCHORS_NORM[target_idx],
                      float(curve[target_idx]), lid, n_ctx))

    B = len(items)
    ctx_a = np.zeros((B, MAX_CONTEXT), np.float32)
    ctx_v = np.zeros((B, MAX_CONTEXT), np.float32)
    ctx_m = np.ones((B, MAX_CONTEXT), dtype=bool)
    q_a = np.zeros((B, 1), np.float32)
    tgt = np.zeros(B, np.float32)
    lid_a = np.zeros(B, np.int64)

    for i, (ca, cv, qa, tv, lid, nc) in enumerate(items):
        ctx_a[i, :nc] = ca
        ctx_v[i, :nc] = cv
        ctx_m[i, :nc] = False
        q_a[i, 0] = qa
        tgt[i] = tv
        lid_a[i] = lid

    return (torch.from_numpy(ctx_a).to(DEVICE),
            torch.from_numpy(ctx_v).to(DEVICE),
            torch.from_numpy(ctx_m).to(DEVICE),
            torch.from_numpy(q_a).to(DEVICE),
            torch.from_numpy(tgt).to(DEVICE),
            torch.from_numpy(lid_a).to(DEVICE))

print("\nBuilding eval sets...")
cal_data = build_eval_set(cal_idx)
print(f"  Cal: {len(cal_data[0])}")

# Free fitting data before training
del all_targets, all_targets_sorted, inner_edges
torch.cuda.empty_cache()

# ══════════════════════════════════════════════════════════════════════════
# STEP 8: Training
# ══════════════════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print("Training Improved LC-PFN")
print(f"{'='*60}")

model = ImprovedLCPFN().to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f"  Parameters: {n_params:,}")
print(f"  Config: d={D_MODEL}, h={NHEAD}, ffn={NHID}, L={NLAYERS}, drop={DROPOUT}")

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=5e-4, total_steps=N_STEPS, pct_start=0.05)
scaler = torch.amp.GradScaler()
train_rng = np.random.default_rng(42)

best_cal_nll = 999
best_state = None
no_imp = 0

# Uniform bin edges for NLL evaluation
uniform_borders = torch.linspace(0, 1, N_BINS + 1, device=DEVICE)

def eval_cal_nll(model_to_eval):
    """Evaluate on cal set: compute NLL incrementally to save memory."""
    model_to_eval.eval()
    with torch.no_grad():
        ca, cv, cm, qa, tgt, lids = cal_data
        n_cal = len(tgt)
        all_nlls = []
        for i in range(0, n_cal, 128):
            j = min(i + 128, n_cal)
            logits = model_to_eval(ca[i:j], cv[i:j], qa[i:j], lids[i:j], cm[i:j])
            nonunif_pmf = criterion.pmf(logits)
            unif_pmf = remap_to_uniform(nonunif_pmf, nonuniform_borders_t)
            bi = (tgt[i:j] * N_BINS).long().clamp(0, N_BINS - 1)
            probs = unif_pmf[torch.arange(j - i, device=DEVICE), bi]
            all_nlls.append(-torch.log(probs))
            del logits, nonunif_pmf, unif_pmf, probs, bi
        nlls = torch.cat(all_nlls)
        med, mean = nlls.median().item(), nlls.mean().item()
        del nlls, all_nlls
        torch.cuda.empty_cache()
        return med, mean

for step in range(N_STEPS):
    model.train()
    ca, cv, cm, qa, tgt, lids = sample_batch(BATCH_SIZE, train_curves, train_rng, use_synthetic=True)

    with torch.amp.autocast(device_type="cuda"):
        logits = model(ca, cv, qa, lids, cm)
        loss = criterion(logits, tgt)

    optimizer.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()
    scheduler.step()

    if (step + 1) % EVAL_EVERY == 0 or step == 0:
        cal_nll, cal_mean = eval_cal_nll(model)

        if cal_nll < best_cal_nll:
            best_cal_nll = cal_nll
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
            marker = " *"
        else:
            no_imp += 1
            marker = ""

        print(f"  Step {step+1:5d}: loss={loss.item():.3f}  cal_NLL={cal_nll:.3f}  "
              f"cal_mean={cal_mean:.3f}  lr={scheduler.get_last_lr()[0]:.6f}"
              f"  [{time.time()-t0:.0f}s]{marker}")

        if no_imp >= PATIENCE:
            print(f"  Early stopping at step {step+1}")
            break

# Load best
model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
model.eval()
print(f"\n  Best cal NLL: {best_cal_nll:.4f}")

# Save weights
torch.save({
    "state": best_state,
    "cal_nll": best_cal_nll,
    "nonuniform_borders": nonuniform_borders,
    "d_model": D_MODEL, "nhead": NHEAD, "nhid": NHID, "nlayers": NLAYERS,
    "dropout": DROPOUT,
}, "experiments/exp057_improved_pfn.pt")
print(f"  Saved experiments/exp057_improved_pfn.pt")

# ══════════════════════════════════════════════════════════════════════════
# STEP 9: Evaluation — CNN+PFN blend on cal set
# ══════════════════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print("Evaluation: CNN+PFN Blend on Cal Set")
print(f"{'='*60}")

# Load CNN ensemble
SEQ_LEN = 50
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

from src.fast_knn import truncnorm_pmf_batch, BIN_EDGES_T

ckpt = torch.load("experiments/exp055_weights.pt", map_location=DEVICE, weights_only=False)
cnn_models = []
for state in ckpt["cnn_states"]:
    m = CurveNet().to(DEVICE); m.load_state_dict(state); m.eval()
    cnn_models.append(m)
cnn_sigma = ckpt.get("cnn_sigma", 0.011)
print(f"  CNN: {len(cnn_models)} models, σ={cnn_sigma}")

# Build CNN cal predictions
print("  Computing CNN cal predictions...")
cal_cnn_pmfs = []
cal_pfn_pmfs = []
cal_targets_list = []
cal_lids_list = []

for ci in cal_idx:
    curve = data[ci]; valid = np.where(~np.isnan(curve))[0]
    if len(valid) < 17: continue
    vals = curve[valid].astype(np.float32)
    lid = int(learner[ci])
    n_keep = len(valid) - 16; kept = valid[:n_keep]
    ti = kept[-1] + 16
    if ti >= 137 or np.isnan(curve[ti]): continue

    # CNN
    n = n_keep; raw = vals[:n][-SEQ_LEN:]
    if len(raw) < SEQ_LEN:
        raw = np.concatenate([np.full(SEQ_LEN-len(raw), raw[0], np.float32), raw])
    seq = torch.from_numpy(raw).unsqueeze(0).to(DEVICE)
    meta = torch.tensor([[lid, min(n,50)/50.0, float(ANCHORS_f[kept[-1]])/10000.0]], device=DEVICE)
    lid_t = torch.tensor([lid], dtype=torch.long, device=DEVICE)
    lv = torch.tensor([float(raw[-1])], device=DEVICE)
    with torch.no_grad():
        delta = torch.stack([m(seq, lid_t, meta) for m in cnn_models]).mean(0)
    cnn_pmf = truncnorm_pmf_batch(lv + delta, torch.full_like(lv, cnn_sigma))[0]
    cal_cnn_pmfs.append(cnn_pmf.cpu())

    # PFN
    n_ctx = min(n_keep, MAX_CONTEXT)
    ctx_a = torch.zeros(1, MAX_CONTEXT, device=DEVICE)
    ctx_v = torch.zeros(1, MAX_CONTEXT, device=DEVICE)
    ctx_m = torch.ones(1, MAX_CONTEXT, dtype=torch.bool, device=DEVICE)
    ctx_a[0, :n_ctx] = torch.from_numpy(LOG_ANCHORS_NORM[kept[-n_ctx:]].copy())
    ctx_v[0, :n_ctx] = torch.from_numpy(vals[:n_keep][-n_ctx:].copy())
    ctx_m[0, :n_ctx] = False
    qa = torch.tensor([[float(LOG_ANCHORS_NORM[ti])]], device=DEVICE)
    lid_pfn = torch.tensor([lid], dtype=torch.long, device=DEVICE)
    with torch.no_grad():
        logits = model(ctx_a, ctx_v, qa, lid_pfn, ctx_m)
        pfn_pmf_nu = criterion.pmf(logits)
        pfn_pmf = remap_to_uniform(pfn_pmf_nu, nonuniform_borders_t)[0]
    cal_pfn_pmfs.append(pfn_pmf.cpu())
    cal_targets_list.append(float(curve[ti]))
    cal_lids_list.append(lid)

cal_cnn_pmfs = torch.stack(cal_cnn_pmfs).to(DEVICE)
cal_pfn_pmfs = torch.stack(cal_pfn_pmfs).to(DEVICE)
cal_targets_t = torch.tensor(cal_targets_list, device=DEVICE)

# Standalone NLLs
def nll_median(pmfs, tgt):
    bi = (tgt * N_BINS).long().clamp(0, N_BINS - 1)
    p = pmfs[torch.arange(len(tgt), device=DEVICE), bi]
    return (-torch.log(p)).median().item()

cnn_nll = nll_median(cal_cnn_pmfs, cal_targets_t)
pfn_nll = nll_median(cal_pfn_pmfs, cal_targets_t)
print(f"\n  CNN standalone cal NLL:  {cnn_nll:.4f}")
print(f"  PFN standalone cal NLL: {pfn_nll:.4f}")

# Blend sweep
print(f"\n  Geometric mean blend sweep:")
best_blend_nll = cnn_nll
best_alpha = 1.0
for alpha_int in range(100, 49, -1):
    alpha = alpha_int / 100.0
    log_ens = alpha * torch.log(cal_cnn_pmfs) + (1 - alpha) * torch.log(cal_pfn_pmfs)
    ens = torch.exp(log_ens - log_ens.max(dim=1, keepdim=True)[0])
    ens = ens / ens.sum(dim=1, keepdim=True)
    nll = nll_median(ens, cal_targets_t)
    if nll < best_blend_nll:
        best_blend_nll = nll; best_alpha = alpha
    if alpha_int % 5 == 0:
        print(f"    α={alpha:.2f}: cal NLL={nll:.4f}")

print(f"\n  Best blend: α={best_alpha:.2f}, cal NLL={best_blend_nll:.4f}")
print(f"  vs CNN-only: {best_blend_nll - cnn_nll:+.4f}")
print(f"  vs PFN-only: {best_blend_nll - pfn_nll:+.4f}")

# Free training memory
del train_curves
torch.cuda.empty_cache()

print(f"\nTotal time: {time.time()-t0:.1f}s")
