"""EXP-058: Custom LC-PFN trained on rich synthetic prior.

True PFN approach: train ONLY on synthetic learning curves from a rich multi-family
parametric prior. At inference, the model does approximate Bayesian prediction.

Curve families: power law, exponential, log-power, MMF, Weibull, saturating growth.
Each with noise, varying lengths, and diverse parameters.

Architecture: same as exp057b (pre-norm transformer, uniform bins, attention mask).
"""
import sys, time
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from src.data import load_train, ANCHORS, N_BINS
from src.fast_knn import truncnorm_pmf_batch, DEVICE

t0 = time.time()
print(f"Device: {DEVICE}")

# ── CONFIG ────────────────────────────────────────────────────────────────
MAX_CONTEXT = 50
ANCHORS_f = ANCHORS.astype(np.float32)
LOG_ANCHORS = np.log1p(ANCHORS_f)
LOG_ANCHORS_NORM = LOG_ANCHORS / LOG_ANCHORS[-1]

D_MODEL, NHEAD, NHID, NLAYERS, DROPOUT = 256, 4, 512, 6, 0.15
BATCH_SIZE = 128
N_STEPS = 20000
EVAL_EVERY = 200
PATIENCE = 30
SEQ_LEN = 50

# ── DATA (only for evaluation) ──────────────────────────────────────────
data, learner = load_train()
rng = np.random.default_rng(42)
train_idx, cal_idx = [], []
for lid in range(12):
    mask = np.where(learner == lid)[0]; perm = rng.permutation(mask)
    nc = int(len(perm) * 0.10)
    cal_idx.extend(perm[:nc]); train_idx.extend(perm[nc:])
cal_idx = np.array(cal_idx)
print(f"Cal: {len(cal_idx)}")

# ── RICH SYNTHETIC PRIOR ─────────────────────────────────────────────────
def power_law(n, a, b, c):
    """y = a * n^(-b) + c — classic learning curve"""
    return a * np.power(n + 1, -b) + c

def exponential_decay(n, a, b, c):
    """y = a * exp(-b*n) + c — exponential convergence"""
    return a * np.exp(-b * n / 1000) + c

def log_power(n, a, b, c):
    """y = a / (1 + b*log(1+n))^c — log-power curve"""
    return a / np.power(1 + b * np.log1p(n), c)

def mmf(n, a, b, c, d):
    """Morgan-Mercer-Flodin: y = (a*b + c*n^d) / (b + n^d)"""
    nd = np.power(n + 1, d)
    return (a * b + c * nd) / (b + nd)

def weibull(n, a, b, c, d):
    """Weibull: y = a * exp(-b * n^c) + d"""
    return a * np.exp(-b * np.power(n / 1000, c)) + d

def saturating(n, a, b, c):
    """Saturating: y = a - (a-c) * (1 - exp(-b*n/1000))"""
    return c + (a - c) * np.exp(-b * n / 1000)

CURVE_FAMILIES = [
    ('power_law', 0.30),
    ('exponential', 0.20),
    ('log_power', 0.15),
    ('mmf', 0.15),
    ('weibull', 0.10),
    ('saturating', 0.10),
]
FAMILY_NAMES = [f[0] for f in CURVE_FAMILIES]
FAMILY_PROBS = np.array([f[1] for f in CURVE_FAMILIES])

def sample_curve(brng):
    """Sample a random learning curve from the prior."""
    family = brng.choice(len(FAMILY_NAMES), p=FAMILY_PROBS)
    n = ANCHORS_f.copy()

    if family == 0:  # power_law
        a = brng.uniform(0.05, 0.8)
        b = brng.uniform(0.05, 0.8)
        c = brng.uniform(0.0, 0.6)
        y = power_law(n, a, b, c)
    elif family == 1:  # exponential
        a = brng.uniform(0.1, 0.8)
        b = brng.uniform(0.5, 5.0)
        c = brng.uniform(0.0, 0.4)
        y = exponential_decay(n, a, b, c)
    elif family == 2:  # log_power
        a = brng.uniform(0.2, 0.9)
        b = brng.uniform(0.05, 0.5)
        c = brng.uniform(0.3, 2.0)
        y = log_power(n, a, b, c)
    elif family == 3:  # mmf
        a = brng.uniform(0.3, 0.9)  # start high
        b = brng.uniform(10, 500)
        c = brng.uniform(0.0, 0.3)  # end low
        d = brng.uniform(0.3, 1.5)
        y = mmf(n, a, b, c, d)
    elif family == 4:  # weibull
        a = brng.uniform(0.1, 0.7)
        b = brng.uniform(0.5, 5.0)
        c = brng.uniform(0.5, 2.0)
        d = brng.uniform(0.0, 0.4)
        y = weibull(n, a, b, c, d)
    else:  # saturating
        a = brng.uniform(0.3, 0.9)  # start high
        b = brng.uniform(0.5, 5.0)
        c = brng.uniform(0.0, 0.3)  # asymptote low
        y = saturating(n, a, b, c)

    # Add noise
    noise_std = brng.uniform(0.001, 0.02)
    y = y + brng.normal(0, noise_std, size=y.shape)
    y = np.clip(y, 0, 1).astype(np.float32)

    # Random number of observed points (matching real data distribution)
    n_obs = brng.integers(17, 138)
    return np.arange(n_obs), y[:n_obs]


# ── BAR DISTRIBUTION ────────────────────────────────────────────────────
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

# ── MODEL ────────────────────────────────────────────────────────────────
class CustomLCPFN(nn.Module):
    def __init__(self, d_model=D_MODEL, nhead=NHEAD, nhid=NHID, nlayers=NLAYERS,
                 num_bins=N_BINS, dropout=DROPOUT):
        super().__init__()
        self.context_embed = nn.Sequential(
            nn.Linear(2, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, d_model))
        self.query_embed = nn.Sequential(
            nn.Linear(1, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, d_model))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=nhid,
            dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=nlayers)
        self.decoder = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, num_bins))

    def forward(self, ctx_a, ctx_v, q_a, ctx_mask=None):
        B, S = ctx_a.shape
        ctx_input = torch.stack([ctx_a, ctx_v], dim=-1)
        ctx_emb = self.context_embed(ctx_input)
        if q_a.dim() == 1: q_a = q_a.unsqueeze(-1)
        q_emb = self.query_embed(q_a)
        if q_emb.dim() == 2: q_emb = q_emb.unsqueeze(1)
        seq = torch.cat([ctx_emb, q_emb], dim=1)

        attn_mask = torch.zeros(S + 1, S + 1, device=seq.device)
        attn_mask[:S, S] = float('-inf')  # context can't see query

        pad_mask = None
        if ctx_mask is not None:
            pad_mask = torch.cat([ctx_mask, torch.zeros(B, 1, dtype=torch.bool, device=seq.device)], dim=1)

        output = self.encoder(seq, mask=attn_mask, src_key_padding_mask=pad_mask)
        return self.decoder(output[:, -1, :])


# ── SAMPLING ─────────────────────────────────────────────────────────────
HORIZONS = [4, 8, 12, 16]
HORIZON_WEIGHTS = [0.1, 0.1, 0.1, 0.7]

def sample_batch(batch_size, brng):
    """Sample batch entirely from synthetic prior."""
    ctx_a = torch.zeros(batch_size, MAX_CONTEXT, device=DEVICE)
    ctx_v = torch.zeros(batch_size, MAX_CONTEXT, device=DEVICE)
    ctx_mask = torch.ones(batch_size, MAX_CONTEXT, dtype=torch.bool, device=DEVICE)
    q_a = torch.zeros(batch_size, 1, device=DEVICE)
    targets = torch.zeros(batch_size, device=DEVICE)

    for b in range(batch_size):
        valid, vals = sample_curve(brng)
        n_total = len(valid)

        # Random context size (leave room for target)
        max_keep = n_total - 16
        if max_keep < 1:
            max_keep = n_total - 1
        min_keep = max(1, min(5, max_keep))
        n_keep = brng.integers(min_keep, max(min_keep, max_keep) + 1)

        kept = valid[:n_keep]
        horizon = brng.choice(HORIZONS, p=HORIZON_WEIGHTS)
        target_idx = min(kept[-1] + horizon, n_total - 1)

        nc = min(n_keep, MAX_CONTEXT)
        ctx_a[b, :nc] = torch.from_numpy(LOG_ANCHORS_NORM[kept[-nc:]].copy())
        ctx_v[b, :nc] = torch.from_numpy(vals[:n_keep][-nc:].copy())
        ctx_mask[b, :nc] = False
        q_a[b, 0] = float(LOG_ANCHORS_NORM[min(target_idx, 136)])
        targets[b] = float(vals[target_idx])

    return ctx_a, ctx_v, ctx_mask, q_a, targets


# ── EVAL SET (real data) ─────────────────────────────────────────────────
def get_observed(curve):
    valid = np.where(~np.isnan(curve))[0]
    return valid, curve[valid].astype(np.float32)

def build_eval_set():
    items = []
    for ci in cal_idx:
        curve = data[ci]; obs_idx, obs_vals = get_observed(curve)
        if len(obs_idx) < 17: continue
        vals = obs_vals.astype(np.float32)
        n_keep = len(obs_idx) - 16; kept = obs_idx[:n_keep]
        ti = kept[-1] + 16
        if ti >= 137 or np.isnan(curve[ti]): continue
        nc = min(n_keep, MAX_CONTEXT)
        items.append((LOG_ANCHORS_NORM[kept[-nc:]], vals[:n_keep][-nc:],
                      LOG_ANCHORS_NORM[ti], float(curve[ti]), nc))
    B = len(items)
    ca = np.zeros((B, MAX_CONTEXT), np.float32); cv = np.zeros((B, MAX_CONTEXT), np.float32)
    cm = np.ones((B, MAX_CONTEXT), dtype=bool)
    qa = np.zeros((B, 1), np.float32); tgt = np.zeros(B, np.float32)
    for i, (a, v, q, t, nc) in enumerate(items):
        ca[i, :nc] = a; cv[i, :nc] = v; cm[i, :nc] = False; qa[i, 0] = q; tgt[i] = t
    return tuple(torch.from_numpy(x).to(DEVICE) for x in [ca, cv, qa, tgt, cm])

cal_data = build_eval_set()
print(f"Cal eval: {len(cal_data[0])}")

# ── TRAINING ─────────────────────────────────────────────────────────────
print(f"\n{'='*60}\nTraining Custom LC-PFN (pure synthetic prior)\n{'='*60}")

model = CustomLCPFN().to(DEVICE)
print(f"  Params: {sum(p.numel() for p in model.parameters()):,}")

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=5e-4, total_steps=N_STEPS, pct_start=0.05)
scaler = torch.amp.GradScaler()
train_rng = np.random.default_rng(123)
best_cal_nll = 999; best_state = None; no_imp = 0

def eval_cal_nll():
    model.eval()
    with torch.no_grad():
        ca, cv, qa, tgt, cm = cal_data
        n = len(tgt); all_nlls = []
        for i in range(0, n, 128):
            j = min(i + 128, n)
            logits = model(ca[i:j], cv[i:j], qa[i:j], cm[i:j])
            pmf = criterion.pmf(logits)
            bi = (tgt[i:j] * N_BINS).long().clamp(0, N_BINS - 1)
            probs = pmf[torch.arange(j - i, device=DEVICE), bi]
            all_nlls.append(-torch.log(probs))
            del logits, pmf, probs
        nlls = torch.cat(all_nlls)
        med, mean = nlls.median().item(), nlls.mean().item()
        del nlls, all_nlls; torch.cuda.empty_cache()
        return med, mean

for step in range(N_STEPS):
    model.train()
    ca, cv, cm, qa, tgt = sample_batch(BATCH_SIZE, train_rng)
    with torch.amp.autocast(device_type="cuda"):
        logits = model(ca, cv, qa, cm)
        loss = criterion(logits, tgt)
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer); scaler.update(); scheduler.step()

    if (step + 1) % EVAL_EVERY == 0 or step == 0:
        cal_nll, cal_mean = eval_cal_nll()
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
torch.save({"state": best_state, "cal_nll": best_cal_nll}, "experiments/exp058_lcpfn.pt")

# ── BLEND WITH CNN ───────────────────────────────────────────────────────
print(f"\n{'='*60}\nBlend with CNN Ensemble\n{'='*60}")

class ResBlock2(nn.Module):
    def __init__(self, ch, k=5):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(ch,ch,k,padding=k//2),nn.BatchNorm1d(ch),nn.ReLU(),
                                  nn.Conv1d(ch,ch,k,padding=k//2),nn.BatchNorm1d(ch))
    def forward(self, x): return torch.relu(self.net(x)+x)

class CurveNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(12, 16)
        self.stem = nn.Sequential(nn.Conv1d(1,64,5,padding=2),nn.BatchNorm1d(64),nn.ReLU())
        self.body = nn.Sequential(ResBlock2(64),ResBlock2(64),ResBlock2(64),ResBlock2(64))
        self.pool = nn.AdaptiveAvgPool1d(8)
        self.head = nn.Sequential(nn.Linear(64*8+16+2,256),nn.ReLU(),nn.Dropout(0.1),
                                  nn.Linear(256,128),nn.ReLU(),nn.Dropout(0.05),nn.Linear(128,1))
    def forward(self,seq,lid,meta):
        x=self.stem(seq.unsqueeze(1));x=self.body(x);x=self.pool(x).flatten(1)
        return self.head(torch.cat([x,self.emb(lid),meta[:,1:]],1)).squeeze(1)

ckpt = torch.load("experiments/exp055_weights.pt", map_location=DEVICE, weights_only=False)
cnn_models = []
for state in ckpt["cnn_states"]:
    m = CurveNet().to(DEVICE); m.load_state_dict(state); m.eval()
    cnn_models.append(m)
cnn_sigma = ckpt.get("cnn_sigma", 0.011)
print(f"  CNN: {len(cnn_models)} models, σ={cnn_sigma}")

# Compute CNN and PFN PMFs on cal set
cal_cnn, cal_pfn, cal_tgt = [], [], []
for ci in cal_idx:
    curve = data[ci]; obs_idx, obs_vals = get_observed(curve)
    if len(obs_idx) < 17: continue
    vals = obs_vals.astype(np.float32); lid = int(learner[ci])
    n_keep = len(obs_idx) - 16; kept = obs_idx[:n_keep]
    ti = kept[-1] + 16
    if ti >= 137 or np.isnan(curve[ti]): continue

    # CNN prediction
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

    # PFN prediction
    nc = min(n_keep, MAX_CONTEXT)
    ca = torch.zeros(1, MAX_CONTEXT, device=DEVICE); cv = torch.zeros(1, MAX_CONTEXT, device=DEVICE)
    cm = torch.ones(1, MAX_CONTEXT, dtype=torch.bool, device=DEVICE)
    ca[0, :nc] = torch.from_numpy(LOG_ANCHORS_NORM[kept[-nc:]].copy())
    cv[0, :nc] = torch.from_numpy(vals[:n_keep][-nc:].copy()); cm[0, :nc] = False
    qa = torch.tensor([[float(LOG_ANCHORS_NORM[ti])]], device=DEVICE)
    with torch.no_grad():
        cal_pfn.append(criterion.pmf(model(ca, cv, qa, cm))[0].cpu())
    cal_tgt.append(float(curve[ti]))

cal_cnn = torch.stack(cal_cnn).to(DEVICE)
cal_pfn = torch.stack(cal_pfn).to(DEVICE)
cal_tgt_t = torch.tensor(cal_tgt, device=DEVICE)

def nll_med(pmfs, tgt):
    bi = (tgt * N_BINS).long().clamp(0, N_BINS - 1)
    return (-torch.log(pmfs[torch.arange(len(tgt), device=DEVICE), bi].clamp(1e-30))).median().item()

cnn_nll = nll_med(cal_cnn, cal_tgt_t)
pfn_nll = nll_med(cal_pfn, cal_tgt_t)
print(f"  CNN cal NLL: {cnn_nll:.4f}")
print(f"  PFN cal NLL: {pfn_nll:.4f}")

best_blend, best_a = cnn_nll, 1.0
for ai in range(100, 49, -5):
    a = ai / 100.0
    le = a * torch.log(cal_cnn.clamp(1e-30)) + (1-a) * torch.log(cal_pfn.clamp(1e-30))
    e = torch.exp(le - le.max(dim=1, keepdim=True)[0])
    e = e / e.sum(dim=1, keepdim=True)
    nll = nll_med(e, cal_tgt_t)
    tag = " *" if nll < best_blend else ""
    print(f"    α={a:.2f}: {nll:.4f}{tag}")
    if nll < best_blend: best_blend = nll; best_a = a

# Fine sweep around best
for ai in range(max(50, int(best_a*100)-5), min(101, int(best_a*100)+6)):
    a = ai / 100.0
    le = a * torch.log(cal_cnn.clamp(1e-30)) + (1-a) * torch.log(cal_pfn.clamp(1e-30))
    e = torch.exp(le - le.max(dim=1, keepdim=True)[0])
    e = e / e.sum(dim=1, keepdim=True)
    nll = nll_med(e, cal_tgt_t)
    if nll < best_blend: best_blend = nll; best_a = a

print(f"\n  Best blend: α={best_a:.2f}, cal NLL={best_blend:.4f} (Δ={best_blend-cnn_nll:+.4f})")
print(f"  Total time: {time.time()-t0:.1f}s")
