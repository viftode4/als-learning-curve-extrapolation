"""EXP-057B: Improved PFN with UNIFORM bins.

Same improvements as 057 but without non-uniform bins (which hurt due to remapping).
Keeps: synthetic augmentation, attention mask, padding mask, pre-norm, GELU, multi-horizon.
"""
import sys, time
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import os, pickle
import numpy as np
import torch
import torch.nn as nn
from src.data import load_train, ANCHORS, N_BINS
from src.fast_knn import compute_nll, DEVICE

t0 = time.time()
print(f"Device: {DEVICE}")

# ── CONFIG ────────────────────────────────────────────────────────────────
MAX_CONTEXT = 50
ANCHORS_f = ANCHORS.astype(np.float32)
LOG_ANCHORS = np.log1p(ANCHORS_f)
LOG_ANCHORS_NORM = LOG_ANCHORS / LOG_ANCHORS[-1]

D_MODEL, NHEAD, NHID, NLAYERS, DROPOUT = 256, 4, 512, 6, 0.15
BATCH_SIZE = 128
N_STEPS = 10000
EVAL_EVERY = 200
PATIENCE = 20
P_SYNTHETIC = 0.5

# ── DATA ──────────────────────────────────────────────────────────────────
data, learner = load_train()
rng = np.random.default_rng(42)
train_idx, cal_idx = [], []
for lid in range(12):
    mask = np.where(learner == lid)[0]; perm = rng.permutation(mask)
    n = len(perm); nc = int(n * 0.10)
    cal_idx.extend(perm[:nc]); train_idx.extend(perm[nc:])
train_idx, cal_idx = np.array(train_idx), np.array(cal_idx)

train_curves = []
for ci in train_idx:
    curve = data[ci]; valid = np.where(~np.isnan(curve))[0]
    if len(valid) >= 17:
        train_curves.append((ci, valid, curve[valid].astype(np.float32)))
print(f"Train: {len(train_idx)}, Cal: {len(cal_idx)}, Valid curves: {len(train_curves)}")

# ── SYNTHETIC PRIOR ───────────────────────────────────────────────────────
def power_law(n, a, b, c):
    return a * np.power(n, -b) + c

FITS_CACHE = "experiments/exp057_fits_cache.pkl"
if os.path.exists(FITS_CACHE):
    with open(FITS_CACHE, "rb") as f:
        fitted_params = pickle.load(f)
    print(f"Loaded cached fits ({sum(len(v) for v in fitted_params.values() if v is not None)} total)")
else:
    from scipy.optimize import curve_fit
    fitted_params = {lid: [] for lid in range(12)}
    for ci, valid, vals in train_curves:
        lid = int(learner[ci])
        try:
            popt, _ = curve_fit(power_law, ANCHORS_f[valid], vals,
                               p0=[0.5, 0.3, vals[-1]], bounds=([0,0,0],[2,2,1]), maxfev=500)
            fitted_params[lid].append(popt)
        except (RuntimeError, ValueError):
            pass
    for lid in range(12):
        fitted_params[lid] = np.array(fitted_params[lid]) if fitted_params[lid] else None
    with open(FITS_CACHE, "wb") as f:
        pickle.dump(fitted_params, f)
    print(f"Fitted {sum(len(v) for v in fitted_params.values() if v is not None)} curves")

nan_patterns = {lid: [] for lid in range(12)}
for ci, valid, vals in train_curves:
    nan_patterns[int(learner[ci])].append(len(valid))

def generate_synthetic_curve(brng, lid):
    params = fitted_params[lid]
    if params is None or len(params) < 5:
        return None
    idx = brng.integers(0, len(params))
    a, b, c = params[idx]
    a = max(0.01, a + brng.normal(0, 0.05))
    b = max(0.01, b + brng.normal(0, 0.05))
    c = np.clip(c + brng.normal(0, 0.02), 0, 0.95)
    curve = np.clip(power_law(ANCHORS_f, a, b, c), 0, 1).astype(np.float32)
    curve += brng.normal(0, 0.005, size=curve.shape).astype(np.float32)
    curve = np.clip(curve, 0, 1)
    n_obs = min(brng.choice(nan_patterns[lid]), 137)
    return np.arange(n_obs), curve[:n_obs], lid

# ── BAR DISTRIBUTION (uniform) ───────────────────────────────────────────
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

borders = torch.linspace(0, 1, N_BINS + 1, device=DEVICE)
criterion = BarDistribution(borders).to(DEVICE)

# ── MODEL ─────────────────────────────────────────────────────────────────
class ImprovedLCPFN(nn.Module):
    def __init__(self, d_model=D_MODEL, nhead=NHEAD, nhid=NHID, nlayers=NLAYERS,
                 num_bins=N_BINS, dropout=DROPOUT):
        super().__init__()
        self.context_embed = nn.Sequential(
            nn.Linear(2, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, d_model))
        self.query_embed = nn.Sequential(
            nn.Linear(1, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, d_model))
        self.learner_embed = nn.Embedding(12, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=nhid,
            dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=nlayers)
        self.decoder = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, num_bins))

    def forward(self, ctx_a, ctx_v, q_a, lid, ctx_mask=None):
        B, S = ctx_a.shape
        ctx_input = torch.stack([ctx_a, ctx_v], dim=-1)
        ctx_emb = self.context_embed(ctx_input)
        if q_a.dim() == 1: q_a = q_a.unsqueeze(-1)
        q_emb = self.query_embed(q_a)
        if q_emb.dim() == 2: q_emb = q_emb.unsqueeze(1)
        lid_emb = self.learner_embed(lid).unsqueeze(1)
        seq = torch.cat([ctx_emb + lid_emb, q_emb + lid_emb], dim=1)

        attn_mask = torch.zeros(S + 1, S + 1, device=seq.device)
        attn_mask[:S, S] = float('-inf')

        pad_mask = None
        if ctx_mask is not None:
            pad_mask = torch.cat([ctx_mask, torch.zeros(B, 1, dtype=torch.bool, device=seq.device)], dim=1)

        output = self.encoder(seq, mask=attn_mask, src_key_padding_mask=pad_mask)
        return self.decoder(output[:, -1, :])

# ── SAMPLING ──────────────────────────────────────────────────────────────
HORIZONS = [4, 8, 12, 16]
HORIZON_WEIGHTS = [0.1, 0.1, 0.1, 0.7]

def sample_batch(batch_size, curves_list, brng, use_synthetic=True):
    ctx_a = torch.zeros(batch_size, MAX_CONTEXT, device=DEVICE)
    ctx_v = torch.zeros(batch_size, MAX_CONTEXT, device=DEVICE)
    ctx_mask = torch.ones(batch_size, MAX_CONTEXT, dtype=torch.bool, device=DEVICE)
    q_a = torch.zeros(batch_size, 1, device=DEVICE)
    targets = torch.zeros(batch_size, device=DEVICE)
    lids = torch.zeros(batch_size, dtype=torch.long, device=DEVICE)

    for b in range(batch_size):
        use_synth = use_synthetic and brng.random() < P_SYNTHETIC
        if use_synth:
            result = generate_synthetic_curve(brng, brng.integers(0, 12))
            if result is not None and len(result[0]) >= 17:
                _fill(b, result[0], result[1], result[2], brng,
                      ctx_a, ctx_v, ctx_mask, q_a, targets, lids, None, None)
                continue
        idx = brng.integers(0, len(curves_list))
        ci, valid, vals = curves_list[idx]
        _fill(b, valid, vals, int(learner[ci]), brng,
              ctx_a, ctx_v, ctx_mask, q_a, targets, lids, data, ci)
    return ctx_a, ctx_v, ctx_mask, q_a, targets, lids

def _fill(b, valid, vals, lid, brng, ctx_a, ctx_v, ctx_mask, q_a, targets, lids, da, ci):
    max_keep = len(valid) - 16
    min_keep = min(10, max(1, max_keep))
    n_keep = brng.integers(min_keep, max(min_keep, max_keep) + 1)
    kept = valid[:n_keep]
    horizon = brng.choice(HORIZONS, p=HORIZON_WEIGHTS)
    target_idx = kept[-1] + horizon

    if da is not None and ci is not None:
        if target_idx >= 137 or np.isnan(da[ci, target_idx]):
            target_idx = kept[-1] + 16
        if target_idx >= 137 or np.isnan(da[ci, target_idx]):
            targets[b] = float(vals[min(n_keep-1, len(vals)-1)])
            q_a[b, 0] = float(LOG_ANCHORS_NORM[min(kept[-1]+16, 136)])
            lids[b] = lid
            nc = min(n_keep, MAX_CONTEXT)
            ctx_a[b, :nc] = torch.from_numpy(LOG_ANCHORS_NORM[kept[-nc:]].copy())
            ctx_v[b, :nc] = torch.from_numpy(vals[:n_keep][-nc:].copy())
            ctx_mask[b, :nc] = False
            return
        targets[b] = float(da[ci, target_idx])
    else:
        if target_idx >= len(vals):
            target_idx = min(kept[-1] + 16, len(vals) - 1)
        targets[b] = float(vals[target_idx])

    q_a[b, 0] = float(LOG_ANCHORS_NORM[min(target_idx, 136)])
    lids[b] = lid
    nc = min(n_keep, MAX_CONTEXT)
    ctx_a[b, :nc] = torch.from_numpy(LOG_ANCHORS_NORM[kept[-nc:]].copy())
    ctx_v[b, :nc] = torch.from_numpy(vals[:n_keep][-nc:].copy())
    ctx_mask[b, :nc] = False

# ── EVAL SET ──────────────────────────────────────────────────────────────
def build_eval_set(curve_indices):
    items = []
    for ci in curve_indices:
        curve = data[ci]; valid = np.where(~np.isnan(curve))[0]
        if len(valid) < 17: continue
        vals = curve[valid].astype(np.float32)
        n_keep = len(valid) - 16; kept = valid[:n_keep]
        ti = kept[-1] + 16
        if ti >= 137 or np.isnan(curve[ti]): continue
        nc = min(n_keep, MAX_CONTEXT)
        items.append((LOG_ANCHORS_NORM[kept[-nc:]], vals[:n_keep][-nc:],
                      LOG_ANCHORS_NORM[ti], float(curve[ti]), int(learner[ci]), nc))
    B = len(items)
    ca = np.zeros((B, MAX_CONTEXT), np.float32); cv = np.zeros((B, MAX_CONTEXT), np.float32)
    cm = np.ones((B, MAX_CONTEXT), dtype=bool)
    qa = np.zeros((B, 1), np.float32); tgt = np.zeros(B, np.float32); la = np.zeros(B, np.int64)
    for i, (a, v, q, t, l, nc) in enumerate(items):
        ca[i,:nc]=a; cv[i,:nc]=v; cm[i,:nc]=False; qa[i,0]=q; tgt[i]=t; la[i]=l
    return tuple(torch.from_numpy(x).to(DEVICE) for x in [ca, cv, qa, tgt, la, cm])

cal_data = build_eval_set(cal_idx)
print(f"Cal: {len(cal_data[0])}")

# ── TRAINING ──────────────────────────────────────────────────────────────
print(f"\n{'='*60}\nTraining Improved LC-PFN (uniform bins)\n{'='*60}")

model = ImprovedLCPFN().to(DEVICE)
print(f"  Params: {sum(p.numel() for p in model.parameters()):,}")

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=5e-4, total_steps=N_STEPS, pct_start=0.05)
scaler = torch.amp.GradScaler()
train_rng = np.random.default_rng(42)
best_cal_nll = 999; best_state = None; no_imp = 0

def eval_cal_nll(mdl):
    mdl.eval()
    with torch.no_grad():
        ca, cv, qa, tgt, la, cm = cal_data
        n = len(tgt); all_nlls = []
        for i in range(0, n, 128):
            j = min(i+128, n)
            logits = mdl(ca[i:j], cv[i:j], qa[i:j], la[i:j], cm[i:j])
            pmf = criterion.pmf(logits)
            bi = (tgt[i:j] * N_BINS).long().clamp(0, N_BINS-1)
            probs = pmf[torch.arange(j-i, device=DEVICE), bi]
            all_nlls.append(-torch.log(probs))
            del logits, pmf, probs
        nlls = torch.cat(all_nlls)
        med, mean = nlls.median().item(), nlls.mean().item()
        del nlls, all_nlls; torch.cuda.empty_cache()
        return med, mean

for step in range(N_STEPS):
    model.train()
    ca, cv, cm, qa, tgt, lids = sample_batch(BATCH_SIZE, train_curves, train_rng)
    with torch.amp.autocast(device_type="cuda"):
        logits = model(ca, cv, qa, lids, cm)
        loss = criterion(logits, tgt)
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer); scaler.update(); scheduler.step()

    if (step+1) % EVAL_EVERY == 0 or step == 0:
        cal_nll, cal_mean = eval_cal_nll(model)
        if cal_nll < best_cal_nll:
            best_cal_nll = cal_nll
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0; m = " *"
        else: no_imp += 1; m = ""
        print(f"  Step {step+1:5d}: loss={loss.item():.3f}  cal={cal_nll:.3f}  mean={cal_mean:.3f}  [{time.time()-t0:.0f}s]{m}")
        if no_imp >= PATIENCE:
            print(f"  Early stopping at step {step+1}"); break

model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()}); model.eval()
print(f"\n  Best cal NLL: {best_cal_nll:.4f}")
torch.save({"state": best_state, "cal_nll": best_cal_nll,
            "d_model": D_MODEL, "nhead": NHEAD, "nhid": NHID, "nlayers": NLAYERS},
           "experiments/exp057b_pfn.pt")

# ── BLEND EVAL ────────────────────────────────────────────────────────────
print(f"\n{'='*60}\nBlend Evaluation\n{'='*60}")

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

from src.fast_knn import truncnorm_pmf_batch

ckpt = torch.load("experiments/exp055_weights.pt", map_location=DEVICE, weights_only=False)
cnn_models = []
for state in ckpt["cnn_states"]:
    m = CurveNet().to(DEVICE); m.load_state_dict(state); m.eval()
    cnn_models.append(m)
cnn_sigma = ckpt.get("cnn_sigma", 0.011)
print(f"  CNN: {len(cnn_models)} models, σ={cnn_sigma}")

cal_cnn, cal_pfn, cal_tgt = [], [], []
for ci in cal_idx:
    curve = data[ci]; valid = np.where(~np.isnan(curve))[0]
    if len(valid) < 17: continue
    vals = curve[valid].astype(np.float32); lid = int(learner[ci])
    n_keep = len(valid)-16; kept = valid[:n_keep]; ti = kept[-1]+16
    if ti >= 137 or np.isnan(curve[ti]): continue

    n = n_keep; raw = vals[:n][-SEQ_LEN:]
    if len(raw) < SEQ_LEN:
        raw = np.concatenate([np.full(SEQ_LEN-len(raw), raw[0], np.float32), raw])
    seq = torch.from_numpy(raw).unsqueeze(0).to(DEVICE)
    meta = torch.tensor([[lid, min(n,50)/50.0, float(ANCHORS_f[kept[-1]])/10000.0]], device=DEVICE)
    lid_t = torch.tensor([lid], dtype=torch.long, device=DEVICE)
    lv = torch.tensor([float(raw[-1])], device=DEVICE)
    with torch.no_grad():
        delta = torch.stack([m(seq, lid_t, meta) for m in cnn_models]).mean(0)
    cal_cnn.append(truncnorm_pmf_batch(lv+delta, torch.full_like(lv, cnn_sigma))[0].cpu())

    nc = min(n_keep, MAX_CONTEXT)
    ca = torch.zeros(1, MAX_CONTEXT, device=DEVICE); cv = torch.zeros(1, MAX_CONTEXT, device=DEVICE)
    cm = torch.ones(1, MAX_CONTEXT, dtype=torch.bool, device=DEVICE)
    ca[0,:nc] = torch.from_numpy(LOG_ANCHORS_NORM[kept[-nc:]].copy())
    cv[0,:nc] = torch.from_numpy(vals[:n_keep][-nc:].copy()); cm[0,:nc] = False
    qa = torch.tensor([[float(LOG_ANCHORS_NORM[ti])]], device=DEVICE)
    lp = torch.tensor([lid], dtype=torch.long, device=DEVICE)
    with torch.no_grad():
        cal_pfn.append(criterion.pmf(model(ca, cv, qa, lp, cm))[0].cpu())
    cal_tgt.append(float(curve[ti]))

cal_cnn = torch.stack(cal_cnn).to(DEVICE)
cal_pfn = torch.stack(cal_pfn).to(DEVICE)
cal_tgt_t = torch.tensor(cal_tgt, device=DEVICE)

def nll_med(pmfs, tgt):
    bi = (tgt * N_BINS).long().clamp(0, N_BINS-1)
    return (-torch.log(pmfs[torch.arange(len(tgt), device=DEVICE), bi])).median().item()

cnn_nll = nll_med(cal_cnn, cal_tgt_t)
pfn_nll = nll_med(cal_pfn, cal_tgt_t)
print(f"  CNN cal NLL:  {cnn_nll:.4f}")
print(f"  PFN cal NLL:  {pfn_nll:.4f}")

best_blend, best_a = cnn_nll, 1.0
for ai in range(100, 49, -1):
    a = ai / 100.0
    le = a * torch.log(cal_cnn) + (1-a) * torch.log(cal_pfn)
    e = torch.exp(le - le.max(dim=1, keepdim=True)[0])
    e = e / e.sum(dim=1, keepdim=True)
    nll = nll_med(e, cal_tgt_t)
    if nll < best_blend: best_blend = nll; best_a = a
    if ai % 5 == 0: print(f"    α={a:.2f}: {nll:.4f}")

print(f"\n  Best blend: α={best_a:.2f}, cal NLL={best_blend:.4f} (Δ={best_blend-cnn_nll:+.4f})")
print(f"  Total time: {time.time()-t0:.1f}s")
