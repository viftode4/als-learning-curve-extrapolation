"""EXP-056: LC-PFN Diagnostic Analysis.

Answers 4 questions:
1. Per-learner NLL breakdown — CNN vs PFN vs blend for each of 12 learner types
2. Per-instance help/hurt analysis — Which curves does PFN improve vs degrade?
3. Catastrophic failure profiling — What characterizes the 18% worst PFN predictions?
4. Optimal per-learner alpha — Should some learners get α=1.0 (CNN only)?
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
print(f"Device: {DEVICE}")

# ══════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════
SEQ_LEN = 50
MAX_CONTEXT = 50
ANCHORS_f = ANCHORS.astype(np.float32)
LOG_ANCHORS = np.log1p(ANCHORS_f)
LOG_ANCHORS_NORM = LOG_ANCHORS / LOG_ANCHORS[-1]
BIN_EDGES_T = torch.linspace(0, 1, N_BINS + 1, device=DEVICE)

# ══════════════════════════════════════════════════════════════════════════
# DATA
# ══════════════════════════════════════════════════════════════════════════
data, learner = load_train()
print(f"Loaded {len(data)} training curves")

# Same split as kaggle_exp054: 90% train, 10% cal
rng = np.random.default_rng(42)
train_idx, cal_idx = [], []
for lid in range(12):
    mask = np.where(learner == lid)[0]; perm = rng.permutation(mask)
    n = len(perm); nc = int(n * 0.10)
    cal_idx.extend(perm[:nc]); train_idx.extend(perm[nc:])
train_idx, cal_idx = np.array(train_idx), np.array(cal_idx)
print(f"  Train: {len(train_idx)}, Cal: {len(cal_idx)}")

# ══════════════════════════════════════════════════════════════════════════
# CNN ARCHITECTURE (same as kaggle_exp054)
# ══════════════════════════════════════════════════════════════════════════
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

# ══════════════════════════════════════════════════════════════════════════
# PFN ARCHITECTURE (same as exp053/kaggle_exp054)
# ══════════════════════════════════════════════════════════════════════════
class BarDistribution(nn.Module):
    def __init__(self, borders):
        super().__init__()
        self.register_buffer('borders', borders)
        self.num_bars = len(borders) - 1
    def forward(self, logits, y):
        target = torch.searchsorted(self.borders, y) - 1
        target = target.clamp(0, self.num_bars - 1)
        return nn.functional.cross_entropy(logits, target)
    def pmf(self, logits):
        return torch.softmax(logits, dim=-1)

class LCPFN(nn.Module):
    def __init__(self, d_model=256, nhead=4, nhid=512, nlayers=6):
        super().__init__()
        self.context_embed = nn.Sequential(nn.Linear(2, d_model), nn.ReLU(), nn.Linear(d_model, d_model))
        self.query_embed = nn.Sequential(nn.Linear(1, d_model), nn.ReLU(), nn.Linear(d_model, d_model))
        self.learner_embed = nn.Embedding(12, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=nhid, dropout=0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=nlayers)
        self.decoder = nn.Linear(d_model, N_BINS)
    def forward(self, ctx_a, ctx_v, q_a, lid):
        ctx_input = torch.stack([ctx_a, ctx_v], dim=-1)
        ctx_emb = self.context_embed(ctx_input)
        q_emb = self.query_embed(q_a.unsqueeze(-1) if q_a.dim() == 1 else q_a)
        if q_emb.dim() == 2: q_emb = q_emb.unsqueeze(1)
        lid_emb = self.learner_embed(lid).unsqueeze(1)
        seq = torch.cat([ctx_emb + lid_emb, q_emb + lid_emb], dim=1)
        output = self.encoder(seq)
        return self.decoder(output[:, -1, :])

borders = torch.linspace(0, 1, N_BINS + 1, device=DEVICE)
bar_criterion = BarDistribution(borders).to(DEVICE)

# ══════════════════════════════════════════════════════════════════════════
# LOAD MODELS
# ══════════════════════════════════════════════════════════════════════════
print("\nLoading models...")

# Load CNN ensemble (exp055 weights)
ckpt = torch.load("experiments/exp055_weights.pt", map_location=DEVICE, weights_only=False)
cnn_models = []
for state in ckpt["cnn_states"]:
    m = CurveNet().to(DEVICE)
    m.load_state_dict(state)
    m.eval()
    cnn_models.append(m)
cnn_sigma = ckpt.get("cnn_sigma", 0.011)
print(f"  CNN: {len(cnn_models)} models, σ={cnn_sigma}")

# Train custom PFN inline (matching kaggle_exp054 split)
import os
pfn_weights_path = "experiments/exp056_pfn_trained.pt"
if os.path.exists(pfn_weights_path):
    print("  Loading cached PFN weights...")
    pfn_ckpt = torch.load(pfn_weights_path, map_location=DEVICE, weights_only=False)
    pfn_model = LCPFN().to(DEVICE)
    pfn_model.load_state_dict(pfn_ckpt["state"])
    pfn_model.eval()
    print(f"  PFN: loaded (cal NLL={pfn_ckpt.get('cal_nll', '?'):.3f})")
else:
    print("  Training PFN from scratch...")
    # Build PFN training curves
    train_curves = []
    for ci in train_idx:
        curve = data[ci]; valid = np.where(~np.isnan(curve))[0]
        if len(valid) < 17: continue
        train_curves.append((ci, valid, curve[valid].astype(np.float32)))
    print(f"    {len(train_curves)} valid PFN training curves")

    def pfn_sample_batch(batch_size, curves_list, brng):
        ctx_a = torch.zeros(batch_size, MAX_CONTEXT, device=DEVICE)
        ctx_v = torch.zeros(batch_size, MAX_CONTEXT, device=DEVICE)
        q_a = torch.zeros(batch_size, 1, device=DEVICE)
        targets = torch.zeros(batch_size, device=DEVICE)
        lids = torch.zeros(batch_size, dtype=torch.long, device=DEVICE)
        indices = brng.integers(0, len(curves_list), size=batch_size)
        for b in range(batch_size):
            ci, valid, vals = curves_list[indices[b]]
            max_keep = len(valid) - 16; min_keep = min(10, max_keep)
            n_keep = brng.integers(min_keep, max_keep + 1)
            kept = valid[:n_keep]; target_idx = kept[-1] + 16
            if target_idx >= 137 or np.isnan(data[ci, target_idx]):
                n_keep = len(valid) - 16; kept = valid[:n_keep]; target_idx = kept[-1] + 16
            if target_idx >= 137 or np.isnan(data[ci, target_idx]):
                targets[b] = float(vals[-1])
                q_a[b, 0] = float(LOG_ANCHORS_NORM[min(kept[-1]+16, 136)])
            else:
                targets[b] = float(data[ci, target_idx])
                q_a[b, 0] = float(LOG_ANCHORS_NORM[target_idx])
            n_ctx = min(n_keep, MAX_CONTEXT)
            ctx_a[b, :n_ctx] = torch.from_numpy(LOG_ANCHORS_NORM[kept[-n_ctx:]].copy())
            ctx_v[b, :n_ctx] = torch.from_numpy(vals[:n_keep][-n_ctx:].copy())
            lids[b] = int(learner[ci])
        return ctx_a, ctx_v, q_a, targets, lids

    # Build PFN cal eval set
    def pfn_build_eval(curve_indices):
        items = []
        for ci in curve_indices:
            curve = data[ci]; valid = np.where(~np.isnan(curve))[0]
            if len(valid) < 17: continue
            vals = curve[valid].astype(np.float32)
            n_keep = len(valid) - 16; kept = valid[:n_keep]; ti = kept[-1] + 16
            if ti >= 137 or np.isnan(curve[ti]): continue
            n_ctx = min(n_keep, MAX_CONTEXT)
            items.append((LOG_ANCHORS_NORM[kept[-n_ctx:]].copy(), vals[:n_keep][-n_ctx:].copy(),
                          float(LOG_ANCHORS_NORM[ti]), float(curve[ti]), int(learner[ci])))
        B = len(items)
        ca = np.zeros((B, MAX_CONTEXT), np.float32); cv = np.zeros((B, MAX_CONTEXT), np.float32)
        qa = np.zeros((B, 1), np.float32); tgt = np.zeros(B, np.float32); la = np.zeros(B, np.int64)
        for i, (a, v, q, t, l) in enumerate(items):
            n = len(a); ca[i,:n] = a; cv[i,:n] = v; qa[i,0] = q; tgt[i] = t; la[i] = l
        return tuple(torch.from_numpy(x).to(DEVICE) for x in [ca, cv, qa, tgt, la])

    pfn_cal_data = pfn_build_eval(cal_idx)

    pfn_model = LCPFN().to(DEVICE)
    print(f"    PFN params: {sum(p.numel() for p in pfn_model.parameters()):,}")
    pfn_opt = torch.optim.AdamW(pfn_model.parameters(), lr=1e-4, weight_decay=1e-4)
    pfn_steps = 5000
    pfn_sched = torch.optim.lr_scheduler.OneCycleLR(pfn_opt, max_lr=5e-4, total_steps=pfn_steps, pct_start=0.05)
    pfn_scaler = torch.amp.GradScaler()
    pfn_rng = np.random.default_rng(42)
    best_pfn_nll = 999; best_pfn_state = None; pfn_no_imp = 0

    def pfn_compute_nll(pmfs_t, tgt_t):
        bin_idx = (tgt_t * N_BINS).long().clamp(0, N_BINS - 1)
        probs = pmfs_t[torch.arange(len(tgt_t), device=DEVICE), bin_idx]
        nlls = -torch.log(probs)
        return nlls.median().item(), nlls.mean().item()

    for step in range(pfn_steps):
        pfn_model.train()
        ca, cv, qa, tgt, lids_b = pfn_sample_batch(512, train_curves, pfn_rng)
        with torch.amp.autocast(device_type="cuda"):
            logits = pfn_model(ca, cv, qa, lids_b)
            loss = bar_criterion(logits, tgt)
        pfn_opt.zero_grad(set_to_none=True)
        pfn_scaler.scale(loss).backward()
        pfn_scaler.unscale_(pfn_opt); torch.nn.utils.clip_grad_norm_(pfn_model.parameters(), 1.0)
        pfn_scaler.step(pfn_opt); pfn_scaler.update(); pfn_sched.step()

        if (step+1) % 200 == 0 or step == 0:
            pfn_model.eval()
            with torch.no_grad():
                pca, pcv, pqa, ptgt, plids = pfn_cal_data
                pmfs_list = []
                for i in range(0, len(ptgt), 2048):
                    j = min(i+2048, len(ptgt))
                    pmfs_list.append(bar_criterion.pmf(pfn_model(pca[i:j], pcv[i:j], pqa[i:j], plids[i:j])))
                cal_pmfs = torch.cat(pmfs_list)
                nll, mn = pfn_compute_nll(cal_pmfs, ptgt)
            if nll < best_pfn_nll:
                best_pfn_nll = nll; best_pfn_state = {k:v.cpu().clone() for k,v in pfn_model.state_dict().items()}
                pfn_no_imp = 0; m = " *"
            else: pfn_no_imp += 1; m = ""
            print(f"    PFN step {step+1:5d}: loss={loss.item():.3f} cal_NLL={nll:.3f}{m}")
            if pfn_no_imp >= 15: print("    PFN early stop"); break

    pfn_model.load_state_dict({k:v.to(DEVICE) for k,v in best_pfn_state.items()})
    pfn_model.eval()
    print(f"    Best PFN cal NLL: {best_pfn_nll:.3f}")

    # Save for reuse
    torch.save({"state": best_pfn_state, "cal_nll": best_pfn_nll}, pfn_weights_path)
    del train_curves; torch.cuda.empty_cache()

# ══════════════════════════════════════════════════════════════════════════
# BUILD CAL SET — per-instance data
# ══════════════════════════════════════════════════════════════════════════
print("\nBuilding cal set predictions...")

# We need per-instance: CNN PMF, PFN PMF, target, learner_id, curve features
cal_cnn_pmfs = []
cal_pfn_pmfs = []
cal_targets = []
cal_lids = []
cal_n_obs = []       # number of observed points (context length)
cal_last_val = []    # last observed value
cal_target_idx = []  # target anchor index
cal_curve_idx = []   # original curve index

for ci in cal_idx:
    curve = data[ci]
    valid = np.where(~np.isnan(curve))[0]
    if len(valid) < 17:
        continue
    vals = curve[valid].astype(np.float32)
    lid = int(learner[ci])

    # Simulate eval task
    n_keep = len(valid) - 16
    kept = valid[:n_keep]
    ti = kept[-1] + 16
    if ti >= 137 or np.isnan(curve[ti]):
        continue
    target_val = float(curve[ti])

    # ── CNN prediction ──
    n = n_keep
    raw = vals[:n][-SEQ_LEN:]
    if len(raw) < SEQ_LEN:
        raw = np.concatenate([np.full(SEQ_LEN - len(raw), raw[0], np.float32), raw])
    seq = torch.from_numpy(raw).unsqueeze(0).to(DEVICE)
    meta = torch.tensor([[lid, min(n, 50) / 50.0, float(ANCHORS_f[kept[-1]]) / 10000.0]], device=DEVICE)
    lid_t = torch.tensor([lid], dtype=torch.long, device=DEVICE)
    lv = torch.tensor([float(raw[-1])], device=DEVICE)
    with torch.no_grad():
        delta = torch.stack([m(seq, lid_t, meta) for m in cnn_models]).mean(0)
    cnn_mu = lv + delta
    cnn_pmf = truncnorm_pmf_batch(cnn_mu, torch.full_like(cnn_mu, cnn_sigma))[0]

    # ── PFN prediction ──
    n_ctx = min(n_keep, MAX_CONTEXT)
    ctx_a = torch.zeros(1, MAX_CONTEXT, device=DEVICE)
    ctx_v = torch.zeros(1, MAX_CONTEXT, device=DEVICE)
    ctx_a[0, :n_ctx] = torch.from_numpy(LOG_ANCHORS_NORM[kept[-n_ctx:]].copy())
    ctx_v[0, :n_ctx] = torch.from_numpy(vals[:n_keep][-n_ctx:].copy())
    q_a = torch.tensor([[float(LOG_ANCHORS_NORM[ti])]], device=DEVICE)
    lid_pfn = torch.tensor([lid], dtype=torch.long, device=DEVICE)
    with torch.no_grad():
        logits = pfn_model(ctx_a, ctx_v, q_a, lid_pfn)
        pfn_pmf = bar_criterion.pmf(logits)[0]

    cal_cnn_pmfs.append(cnn_pmf.cpu())
    cal_pfn_pmfs.append(pfn_pmf.cpu())
    cal_targets.append(target_val)
    cal_lids.append(lid)
    cal_n_obs.append(n_keep)
    cal_last_val.append(float(raw[-1]))
    cal_target_idx.append(ti)
    cal_curve_idx.append(ci)

# Stack everything
cal_cnn_pmfs = torch.stack(cal_cnn_pmfs).to(DEVICE)  # (N, 1000)
cal_pfn_pmfs = torch.stack(cal_pfn_pmfs).to(DEVICE)  # (N, 1000)
cal_targets = np.array(cal_targets, dtype=np.float32)
cal_lids = np.array(cal_lids, dtype=np.int64)
cal_n_obs = np.array(cal_n_obs)
cal_last_val = np.array(cal_last_val, dtype=np.float32)
cal_target_idx = np.array(cal_target_idx)
cal_targets_t = torch.from_numpy(cal_targets).to(DEVICE)

N = len(cal_targets)
print(f"  Cal samples: {N}")
print(f"  Time so far: {time.time()-t0:.1f}s")

# ══════════════════════════════════════════════════════════════════════════
# COMPUTE PER-INSTANCE NLLs
# ══════════════════════════════════════════════════════════════════════════
def per_instance_nll(pmfs, targets_t):
    """Returns (N,) tensor of NLLs."""
    bin_idx = (targets_t * N_BINS).long().clamp(0, N_BINS - 1)
    probs = pmfs[torch.arange(len(targets_t), device=DEVICE), bin_idx]
    return -torch.log(probs)

cnn_nlls = per_instance_nll(cal_cnn_pmfs, cal_targets_t).cpu().numpy()
pfn_nlls = per_instance_nll(cal_pfn_pmfs, cal_targets_t).cpu().numpy()

# Blend at various alphas
def blend_nll(alpha):
    log_ens = alpha * torch.log(cal_cnn_pmfs) + (1 - alpha) * torch.log(cal_pfn_pmfs)
    ens_pmf = torch.exp(log_ens - log_ens.max(dim=1, keepdim=True)[0])
    ens_pmf = ens_pmf / ens_pmf.sum(dim=1, keepdim=True)
    return per_instance_nll(ens_pmf, cal_targets_t).cpu().numpy()

blend80_nlls = blend_nll(0.80)
blend90_nlls = blend_nll(0.90)
blend95_nlls = blend_nll(0.95)

# ══════════════════════════════════════════════════════════════════════════
# ANALYSIS 1: Per-Learner NLL Breakdown
# ══════════════════════════════════════════════════════════════════════════
print(f"\n{'='*70}")
print("ANALYSIS 1: Per-Learner NLL Breakdown")
print(f"{'='*70}")
print(f"{'Learner':>8} {'N':>5} {'CNN med':>8} {'PFN med':>8} {'α=0.80':>8} {'α=0.90':>8} {'α=0.95':>8} {'Best':>6}")
print("-" * 70)

for lid in range(12):
    mask = cal_lids == lid
    n = mask.sum()
    if n == 0:
        continue
    cnn_med = np.median(cnn_nlls[mask])
    pfn_med = np.median(pfn_nlls[mask])
    b80 = np.median(blend80_nlls[mask])
    b90 = np.median(blend90_nlls[mask])
    b95 = np.median(blend95_nlls[mask])
    best_val = min(cnn_med, pfn_med, b80, b90, b95)
    best_label = {cnn_med: "CNN", pfn_med: "PFN", b80: "α0.80", b90: "α0.90", b95: "α0.95"}[best_val]
    print(f"  L{lid:02d}  {n:5d} {cnn_med:8.3f} {pfn_med:8.3f} {b80:8.3f} {b90:8.3f} {b95:8.3f} {best_label:>6}")

# Overall
print("-" * 70)
print(f"  ALL  {N:5d} {np.median(cnn_nlls):8.3f} {np.median(pfn_nlls):8.3f} "
      f"{np.median(blend80_nlls):8.3f} {np.median(blend90_nlls):8.3f} {np.median(blend95_nlls):8.3f}")

# ══════════════════════════════════════════════════════════════════════════
# ANALYSIS 2: Per-Instance Help/Hurt Analysis
# ══════════════════════════════════════════════════════════════════════════
print(f"\n{'='*70}")
print("ANALYSIS 2: Per-Instance Help/Hurt (α=0.80 blend vs CNN-only)")
print(f"{'='*70}")

delta_nll = blend80_nlls - cnn_nlls  # negative = blend helps, positive = blend hurts
helped = delta_nll < -0.01
hurt = delta_nll > 0.01
neutral = ~helped & ~hurt

print(f"  Blend HELPS:   {helped.sum():5d} ({100*helped.mean():.1f}%) — mean improvement: {delta_nll[helped].mean():.3f}")
print(f"  Blend HURTS:   {hurt.sum():5d} ({100*hurt.mean():.1f}%) — mean degradation:  {delta_nll[hurt].mean():+.3f}")
print(f"  Neutral:       {neutral.sum():5d} ({100*neutral.mean():.1f}%)")

# Per-learner help/hurt
print(f"\n  Per-learner help/hurt breakdown:")
print(f"  {'Learner':>8} {'N':>5} {'Helped%':>8} {'Hurt%':>8} {'MeanΔ':>8}")
print("  " + "-" * 42)
for lid in range(12):
    lm = cal_lids == lid
    n = lm.sum()
    if n == 0: continue
    d = delta_nll[lm]
    h_pct = 100 * (d < -0.01).mean()
    u_pct = 100 * (d > 0.01).mean()
    print(f"    L{lid:02d}  {n:5d} {h_pct:7.1f}% {u_pct:7.1f}% {d.mean():+8.4f}")

# Characterize helped vs hurt curves
print(f"\n  Feature comparison (helped vs hurt):")
for label, mask in [("Helped", helped), ("Hurt", hurt)]:
    if mask.sum() == 0: continue
    print(f"    {label}:")
    print(f"      n_obs:      mean={cal_n_obs[mask].mean():.1f}, median={np.median(cal_n_obs[mask]):.0f}")
    print(f"      last_val:   mean={cal_last_val[mask].mean():.3f}, median={np.median(cal_last_val[mask]):.3f}")
    print(f"      target_idx: mean={cal_target_idx[mask].mean():.1f}, median={np.median(cal_target_idx[mask]):.0f}")
    print(f"      CNN NLL:    mean={cnn_nlls[mask].mean():.3f}, median={np.median(cnn_nlls[mask]):.3f}")
    print(f"      PFN NLL:    mean={pfn_nlls[mask].mean():.3f}, median={np.median(pfn_nlls[mask]):.3f}")

# ══════════════════════════════════════════════════════════════════════════
# ANALYSIS 3: Catastrophic PFN Failure Profiling
# ══════════════════════════════════════════════════════════════════════════
print(f"\n{'='*70}")
print("ANALYSIS 3: Catastrophic PFN Failure Profiling")
print(f"{'='*70}")

# Define catastrophic = top 18% worst PFN NLLs
threshold_pct = 82
threshold = np.percentile(pfn_nlls, threshold_pct)
catastrophic = pfn_nlls >= threshold
normal = pfn_nlls < np.percentile(pfn_nlls, 50)  # bottom 50% as "normal"

print(f"  Threshold (P{threshold_pct}): NLL >= {threshold:.3f}")
print(f"  Catastrophic: {catastrophic.sum()} samples ({100*catastrophic.mean():.1f}%)")
print(f"  Normal (P50): {normal.sum()} samples")

print(f"\n  Feature comparison:")
for label, mask in [("Catastrophic", catastrophic), ("Normal", normal)]:
    print(f"    {label} (n={mask.sum()}):")
    print(f"      n_obs:      mean={cal_n_obs[mask].mean():.1f}, std={cal_n_obs[mask].std():.1f}")
    print(f"      last_val:   mean={cal_last_val[mask].mean():.3f}, std={cal_last_val[mask].std():.3f}")
    print(f"      target_idx: mean={cal_target_idx[mask].mean():.1f}")
    print(f"      CNN NLL:    mean={cnn_nlls[mask].mean():.3f}, median={np.median(cnn_nlls[mask]):.3f}")
    print(f"      PFN NLL:    mean={pfn_nlls[mask].mean():.3f}, median={np.median(pfn_nlls[mask]):.3f}")

# Per-learner catastrophic rate
print(f"\n  Per-learner catastrophic rate:")
print(f"  {'Learner':>8} {'N':>5} {'Cat%':>7} {'CatPFN':>8} {'CatCNN':>8} {'PFN>CNN%':>9}")
print("  " + "-" * 50)
for lid in range(12):
    lm = cal_lids == lid
    n = lm.sum()
    if n == 0: continue
    cat_mask = catastrophic & lm
    cat_rate = 100 * cat_mask.sum() / n
    cat_pfn = np.median(pfn_nlls[cat_mask]) if cat_mask.sum() > 0 else 0
    cat_cnn = np.median(cnn_nlls[cat_mask]) if cat_mask.sum() > 0 else 0
    pfn_worse = 100 * ((pfn_nlls[lm] > cnn_nlls[lm]).sum() / n)
    print(f"    L{lid:02d}  {n:5d} {cat_rate:6.1f}% {cat_pfn:8.3f} {cat_cnn:8.3f} {pfn_worse:8.1f}%")

# Where PFN is much worse than CNN
pfn_excess = pfn_nlls - cnn_nlls
big_fail = pfn_excess > 2.0  # PFN NLL > CNN NLL + 2
print(f"\n  Extreme PFN failures (PFN NLL > CNN NLL + 2): {big_fail.sum()}")
if big_fail.sum() > 0:
    print(f"    Mean PFN NLL: {pfn_nlls[big_fail].mean():.1f}, Mean CNN NLL: {cnn_nlls[big_fail].mean():.1f}")
    print(f"    n_obs range: [{cal_n_obs[big_fail].min()}, {cal_n_obs[big_fail].max()}]")
    print(f"    last_val range: [{cal_last_val[big_fail].min():.3f}, {cal_last_val[big_fail].max():.3f}]")
    for lid in range(12):
        c = (big_fail & (cal_lids == lid)).sum()
        if c > 0:
            print(f"    L{lid:02d}: {c} extreme failures")

# ══════════════════════════════════════════════════════════════════════════
# ANALYSIS 4: Optimal Per-Learner Alpha
# ══════════════════════════════════════════════════════════════════════════
print(f"\n{'='*70}")
print("ANALYSIS 4: Optimal Per-Learner Alpha")
print(f"{'='*70}")

alphas = [1.00, 0.99, 0.98, 0.97, 0.95, 0.93, 0.90, 0.85, 0.80, 0.70, 0.60, 0.50]

# Pre-compute blend NLLs for all alphas
all_blend_nlls = {}
for alpha in alphas:
    if alpha == 1.0:
        all_blend_nlls[alpha] = cnn_nlls.copy()
    else:
        all_blend_nlls[alpha] = blend_nll(alpha)

print(f"\n{'Learner':>8} {'N':>5} {'BestAlpha':>10} {'BestNLL':>8} {'CNN-only':>9} {'Δ':>8} {'Action':>10}")
print("-" * 65)

per_learner_best = {}
for lid in range(12):
    lm = cal_lids == lid
    n = lm.sum()
    if n == 0: continue
    best_alpha, best_nll = 1.0, np.median(cnn_nlls[lm])
    cnn_only_nll = best_nll
    for alpha in alphas:
        nll = np.median(all_blend_nlls[alpha][lm])
        if nll < best_nll:
            best_nll = nll
            best_alpha = alpha
    delta = best_nll - cnn_only_nll
    action = "CNN only" if best_alpha >= 0.99 else f"blend {best_alpha:.2f}"
    per_learner_best[lid] = best_alpha
    print(f"  L{lid:02d}  {n:5d}  α={best_alpha:.2f}   {best_nll:8.3f} {cnn_only_nll:9.3f} {delta:+8.4f} {action:>10}")

# Simulate per-learner alpha strategy
print(f"\n--- Simulated per-learner alpha strategy ---")
per_learner_nlls = np.zeros(N)
for lid in range(12):
    lm = cal_lids == lid
    if lm.sum() == 0: continue
    alpha = per_learner_best[lid]
    per_learner_nlls[lm] = all_blend_nlls[alpha][lm]

print(f"  Per-learner alpha:  median NLL = {np.median(per_learner_nlls):.4f}")
print(f"  CNN-only (α=1.0):   median NLL = {np.median(cnn_nlls):.4f}")
print(f"  Global α=0.80:      median NLL = {np.median(blend80_nlls):.4f}")
print(f"  Global α=0.90:      median NLL = {np.median(blend90_nlls):.4f}")
print(f"  Global α=0.95:      median NLL = {np.median(blend95_nlls):.4f}")
print(f"  Improvement over CNN: {np.median(per_learner_nlls) - np.median(cnn_nlls):+.4f}")

# ══════════════════════════════════════════════════════════════════════════
# DETAILED ALPHA SWEEP (fine-grained) per learner
# ══════════════════════════════════════════════════════════════════════════
print(f"\n--- Fine-grained alpha sweep per learner ---")
fine_alphas = np.arange(100, 49, -1) / 100.0  # 1.00 to 0.50

# Precompute all blend NLLs at once
print("  Precomputing blend NLLs for 51 alphas...")
fine_blend_nlls = {}
for alpha in fine_alphas:
    if alpha == 1.0:
        fine_blend_nlls[alpha] = cnn_nlls.copy()
    else:
        fine_blend_nlls[alpha] = blend_nll(alpha)

for lid in range(12):
    lm = cal_lids == lid
    n = lm.sum()
    if n == 0: continue
    best_a, best_n = 1.0, np.median(cnn_nlls[lm])
    for alpha in fine_alphas:
        nll = np.median(fine_blend_nlls[alpha][lm])
        if nll < best_n:
            best_n = nll; best_a = alpha
    print(f"  L{lid:02d}: best α={best_a:.2f}  NLL={best_n:.4f}  (CNN={np.median(cnn_nlls[lm]):.4f}, Δ={best_n - np.median(cnn_nlls[lm]):+.4f})")

# ══════════════════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════════════════
print(f"\n{'='*70}")
print("SUMMARY & RECOMMENDATIONS")
print(f"{'='*70}")
print(f"  PFN standalone:    median NLL = {np.median(pfn_nlls):.3f}")
print(f"  CNN standalone:    median NLL = {np.median(cnn_nlls):.3f}")
print(f"  Best global blend: check table above")
print(f"  Per-learner alpha: median NLL = {np.median(per_learner_nlls):.4f}")
print(f"\n  Learners where PFN helps (α < 0.99):")
for lid, alpha in per_learner_best.items():
    if alpha < 0.99:
        lm = cal_lids == lid
        print(f"    L{lid:02d}: α={alpha:.2f} (n={lm.sum()})")
print(f"\n  Learners where CNN-only is best:")
for lid, alpha in per_learner_best.items():
    if alpha >= 0.99:
        lm = cal_lids == lid
        print(f"    L{lid:02d}: CNN only (n={lm.sum()})")

print(f"\nTotal time: {time.time()-t0:.1f}s")
