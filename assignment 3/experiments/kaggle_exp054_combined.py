"""
KAGGLE NOTEBOOK: Combined — Custom PFN + 10-seed mu-weighted CNN ensemble.

Part 1: Train custom PFN on LCDB curves (~15 min)
Part 2: Train 10 mu-weighted CNN models (~30 min)
Part 3: Sweep ensemble blend on cal set
Part 4: Generate submission

Total: ~50 min on T4 GPU.
"""
import sys, time, os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import h5py
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
t0 = time.time()

# ══════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════
N_BINS = 1000
N_ENS = 10
CNN_SEEDS = [0, 7, 14, 21, 28, 35, 42, 49, 56, 63]
SEQ_LEN = 50
ANCHORS = np.ceil(16 * 2 ** (np.arange(137) / 8)).astype(int)
ANCHORS_f = ANCHORS.astype(np.float32)
LOG_ANCHORS = np.log1p(ANCHORS_f)
LOG_ANCHORS_NORM = LOG_ANCHORS / LOG_ANCHORS[-1]
MAX_CONTEXT = 50
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BIN_EDGES_T = torch.linspace(0, 1, N_BINS + 1, device=DEVICE)

if os.path.exists("/kaggle/input"):
    DATA_DIR = "/kaggle/input/lcdb-learning-curves-data"
    TRAIN_PATH = os.path.join(DATA_DIR, "LCDB11_ER_train.hdf5")
    EVAL_PATH = os.path.join(DATA_DIR, "LCDB11_ER_eval.hdf5")
    OUTPUT_DIR = "/kaggle/working"
else:
    TRAIN_PATH = "LCDB11_ER_train.hdf5"
    EVAL_PATH = "LCDB11_ER_eval.hdf5"
    OUTPUT_DIR = "submissions"

print(f"Device: {DEVICE}")

# ══════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════════════════════
def load_hdf5(path):
    with h5py.File(path, "r") as f:
        return f["error rate"][:], f["learner"][:].flatten()

data, learner = load_hdf5(TRAIN_PATH)
print(f"Loaded {len(data)} training curves")

# Split: 90% train, 10% cal
rng = np.random.default_rng(42)
train_idx, cal_idx = [], []
for lid in range(12):
    mask = np.where(learner == lid)[0]; perm = rng.permutation(mask)
    n = len(perm); nc = int(n * 0.10)
    cal_idx.extend(perm[:nc]); train_idx.extend(perm[nc:])
train_idx, cal_idx = np.array(train_idx), np.array(cal_idx)
print(f"  Train: {len(train_idx)}, Cal: {len(cal_idx)}")

# ══════════════════════════════════════════════════════════════════════════
# SHARED HELPERS
# ══════════════════════════════════════════════════════════════════════════
def truncnorm_pmf_batch(locs, scales):
    edges = BIN_EDGES_T.unsqueeze(0)
    z = (edges - locs.unsqueeze(1)) / scales.unsqueeze(1)
    cdf = 0.5 * (1 + torch.erf(z / 1.4142135623730951))
    cdf_0 = cdf[:, 0:1]; cdf_1 = cdf[:, -1:]
    cdf = (cdf - cdf_0) / (cdf_1 - cdf_0 + 1e-10)
    pmf = torch.diff(cdf, dim=1).clamp(min=1e-10)
    return pmf / pmf.sum(dim=1, keepdim=True)

def compute_nll(pmfs, targets):
    bin_idx = (targets * N_BINS).long().clamp(0, N_BINS - 1)
    probs = pmfs[torch.arange(len(targets), device=DEVICE), bin_idx]
    nlls = -torch.log(probs)
    return nlls.median().item(), nlls.mean().item()

def to_gpu(*a): return [torch.from_numpy(x).to(DEVICE) for x in a]


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PART 1: CUSTOM PFN                                                    ║
# ╚══════════════════════════════════════════════════════════════════════════╝
print(f"\n{'='*60}")
print("PART 1: Training Custom LC-PFN")
print(f"{'='*60}")

# PFN training curves
train_curves = []
for ci in train_idx:
    curve = data[ci]; valid = np.where(~np.isnan(curve))[0]
    if len(valid) < 17: continue
    train_curves.append((ci, valid, curve[valid].astype(np.float32)))
print(f"  {len(train_curves)} valid PFN training curves")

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
bar_criterion = BarDistribution(borders).to(DEVICE)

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

pfn_cal = pfn_build_eval(cal_idx)
print(f"  PFN cal set: {len(pfn_cal[0])}")

# Train PFN
pfn_model = LCPFN(d_model=256, nhead=4, nhid=512, nlayers=6).to(DEVICE)
print(f"  PFN params: {sum(p.numel() for p in pfn_model.parameters()):,}")
pfn_opt = torch.optim.AdamW(pfn_model.parameters(), lr=1e-4, weight_decay=1e-4)
pfn_steps = 5000
pfn_sched = torch.optim.lr_scheduler.OneCycleLR(pfn_opt, max_lr=5e-4, total_steps=pfn_steps, pct_start=0.05)
pfn_scaler = torch.amp.GradScaler()
pfn_rng = np.random.default_rng(42)
best_pfn_nll = 999; best_pfn_state = None; pfn_no_imp = 0

for step in range(pfn_steps):
    pfn_model.train()
    ca, cv, qa, tgt, lids = pfn_sample_batch(512, train_curves, pfn_rng)
    with torch.amp.autocast(device_type="cuda"):
        logits = pfn_model(ca, cv, qa, lids)
        loss = bar_criterion(logits, tgt)
    pfn_opt.zero_grad(set_to_none=True)
    pfn_scaler.scale(loss).backward()
    pfn_scaler.unscale_(pfn_opt); torch.nn.utils.clip_grad_norm_(pfn_model.parameters(), 1.0)
    pfn_scaler.step(pfn_opt); pfn_scaler.update(); pfn_sched.step()

    if (step+1) % 200 == 0 or step == 0:
        pfn_model.eval()
        with torch.no_grad():
            pca, pcv, pqa, ptgt, plids = pfn_cal
            pmfs_list = []
            for i in range(0, len(ptgt), 2048):
                j = min(i+2048, len(ptgt))
                pmfs_list.append(bar_criterion.pmf(pfn_model(pca[i:j], pcv[i:j], pqa[i:j], plids[i:j])))
            cal_pmfs = torch.cat(pmfs_list)
            nll, mn = compute_nll(cal_pmfs, ptgt)
        if nll < best_pfn_nll:
            best_pfn_nll = nll; best_pfn_state = {k:v.cpu().clone() for k,v in pfn_model.state_dict().items()}
            pfn_no_imp = 0; m = " *"
        else: pfn_no_imp += 1; m = ""
        print(f"  PFN step {step+1:5d}: loss={loss.item():.3f} cal_NLL={nll:.3f} mean={mn:.3f} [{time.time()-t0:.0f}s]{m}")
        if pfn_no_imp >= 15: print("  PFN early stop"); break

pfn_model.load_state_dict({k:v.to(DEVICE) for k,v in best_pfn_state.items()})
pfn_model.eval()
print(f"  Best PFN cal NLL: {best_pfn_nll:.3f}")

# Free PFN training memory
del train_curves; torch.cuda.empty_cache()


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PART 2: 10-SEED MU-WEIGHTED CNN ENSEMBLE                              ║
# ╚══════════════════════════════════════════════════════════════════════════╝
print(f"\n{'='*60}")
print("PART 2: Training 10-seed mu-weighted CNN ensemble")
print(f"{'='*60}")

def build_cnn_examples(curve_indices, multi_truncate=True):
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
            last_val = float(raw[-1]); delta = float(curve[ti]) - last_val
            seqs.append(raw); lids.append(lid); n_obs_a.append(min(n,50)/50.0)
            last_anc_a.append(float(ANCHORS_f[kept[-1]])/10000.0)
            last_vals.append(last_val); targets_delta.append(delta)
    return (np.stack(seqs).astype(np.float32),
            np.column_stack([lids, n_obs_a, last_anc_a]).astype(np.float32),
            np.array(last_vals, np.float32), np.array(targets_delta, np.float32))

print("Building CNN datasets...")
tr_s, tr_m, tr_lv, tr_td = build_cnn_examples(train_idx, True)
ca_s, ca_m, ca_lv, ca_td = build_cnn_examples(cal_idx, False)
print(f"  Train={len(tr_td)}, Cal={len(ca_td)}")

tr_yt = tr_lv + tr_td
w_mu = np.ones(len(tr_yt), np.float32)
w_mu[tr_yt > 0.2] = 2.0; w_mu[tr_yt > 0.4] = 3.0; w_mu /= w_mu.mean()

tr_s_g, tr_m_g, tr_td_g, tr_lv_g = to_gpu(tr_s, tr_m, tr_td, tr_lv); tr_l_g = tr_m_g[:,0].long()
w_mu_g = torch.from_numpy(w_mu).to(DEVICE)
ca_s_g, ca_m_g, ca_lv_g = to_gpu(ca_s, ca_m, ca_lv); ca_l_g = ca_m_g[:,0].long()
ca_yt_g = ca_lv_g + torch.from_numpy(ca_td).to(DEVICE)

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

def train_cnn(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    mdl = CurveNet().to(DEVICE)
    dl = DataLoader(TensorDataset(tr_s_g, tr_l_g, tr_m_g, tr_td_g, w_mu_g),
                    batch_size=8192, shuffle=True, generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, epochs=40,
                                              steps_per_epoch=len(dl), pct_start=0.1)
    scaler = torch.amp.GradScaler()
    best_mae=999; best_st=None; no_imp=0
    for epoch in range(40):
        mdl.train()
        for sb, lb, mb, td_b, wb in dl:
            with torch.amp.autocast(device_type="cuda"):
                pred = mdl(sb, lb, mb)
                per_sample = nn.functional.huber_loss(pred, td_b, delta=0.02, reduction='none')
                loss = (wb * per_sample).mean()
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step()
        mdl.eval()
        with torch.no_grad():
            mae=torch.abs(ca_lv_g+mdl(ca_s_g,ca_l_g,ca_m_g)-ca_yt_g).mean().item()
        if mae<best_mae: best_mae=mae;best_st={k:v.clone() for k,v in mdl.state_dict().items()};no_imp=0
        else: no_imp+=1
        if no_imp>=8: break
    mdl.load_state_dict(best_st); mdl.eval()
    return mdl, best_mae

cnn_models = []
cnn_states = []
for i, seed in enumerate(CNN_SEEDS):
    ts = time.time()
    mdl, mae = train_cnn(seed)
    cnn_models.append(mdl)
    cnn_states.append({k:v.cpu() for k,v in mdl.state_dict().items()})
    print(f"  CNN {i+1}/{N_ENS} (seed={seed}): MAE={mae:.4f} ({time.time()-ts:.0f}s) [{time.time()-t0:.0f}s total]")

# Calibrate CNN sigma
with torch.no_grad():
    ca_cnn_delta = torch.stack([m(ca_s_g, ca_l_g, ca_m_g) for m in cnn_models]).mean(0)
    ca_cnn_mu = ca_lv_g + ca_cnn_delta

best_sigma, best_cnn_nll = 0.011, 999
for s_int in range(5, 35):
    s = s_int / 1000.0
    pmfs = truncnorm_pmf_batch(ca_cnn_mu, torch.full_like(ca_cnn_mu, s))
    nll, _ = compute_nll(pmfs, ca_yt_g)
    if nll < best_cnn_nll: best_cnn_nll = nll; best_sigma = s
print(f"\n  CNN best sigma: {best_sigma:.3f}, cal NLL: {best_cnn_nll:.3f}")


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PART 3: ENSEMBLE BLEND SWEEP                                          ║
# ╚══════════════════════════════════════════════════════════════════════════╝
print(f"\n{'='*60}")
print("PART 3: Ensemble blend sweep (CNN + PFN)")
print(f"{'='*60}")

# Get PFN cal PMFs
with torch.no_grad():
    pca, pcv, pqa, ptgt, plids = pfn_cal
    pfn_pmfs_list = []
    for i in range(0, len(ptgt), 2048):
        j = min(i+2048, len(ptgt))
        pfn_pmfs_list.append(bar_criterion.pmf(pfn_model(pca[i:j], pcv[i:j], pqa[i:j], plids[i:j])))
    cal_pfn_pmfs = torch.cat(pfn_pmfs_list)

# CNN cal PMFs
cal_cnn_pmfs = truncnorm_pmf_batch(ca_cnn_mu, torch.full_like(ca_cnn_mu, best_sigma))

print(f"  CNN standalone cal NLL: {best_cnn_nll:.3f}")
pfn_nll, _ = compute_nll(cal_pfn_pmfs, ptgt)
print(f"  PFN standalone cal NLL: {pfn_nll:.3f}")

# Geometric mean sweep
print("\n  Geometric mean sweep (α = CNN weight):")
best_blend_nll = best_cnn_nll; best_alpha = 1.0
for alpha_int in range(100, 79, -1):
    alpha = alpha_int / 100.0
    log_ens = alpha * torch.log(cal_cnn_pmfs) + (1 - alpha) * torch.log(cal_pfn_pmfs)
    ens_pmf = torch.exp(log_ens - log_ens.max(dim=1, keepdim=True)[0])
    ens_pmf = ens_pmf / ens_pmf.sum(dim=1, keepdim=True)
    nll, _ = compute_nll(ens_pmf, ca_yt_g)
    if nll < best_blend_nll: best_blend_nll = nll; best_alpha = alpha
    if alpha_int % 2 == 0:
        print(f"    α={alpha:.2f}: cal NLL={nll:.3f}")

print(f"\n  Best blend: α={best_alpha:.2f}, cal NLL={best_blend_nll:.3f}")
print(f"  vs CNN only: {best_blend_nll - best_cnn_nll:+.3f}")


# ╔══════════════════════════════════════════════════════════════════════════╗
# ║  PART 4: GENERATE SUBMISSIONS                                          ║
# ╚══════════════════════════════════════════════════════════════════════════╝
print(f"\n{'='*60}")
print("PART 4: Generating submissions")
print(f"{'='*60}")

eval_data, eval_learner = load_hdf5(EVAL_PATH)
n_eval = len(eval_data)

# Generate CNN PMFs for eval
cnn_pmfs_eval = np.zeros((n_eval, N_BINS), dtype=np.float32)
pfn_pmfs_eval = np.zeros((n_eval, N_BINS), dtype=np.float32)

for i in range(n_eval):
    curve = eval_data[i]
    valid = np.where(~np.isnan(curve))[0]
    lid = int(eval_learner[i])

    if len(valid) < 1:
        cnn_pmfs_eval[i] = np.ones(N_BINS) / N_BINS
        pfn_pmfs_eval[i] = np.ones(N_BINS) / N_BINS
        continue

    vals = curve[valid].astype(np.float32)
    n = len(vals)
    target_idx = min(valid[-1] + 16, 136)

    # CNN prediction
    raw = (vals[-SEQ_LEN:] if n >= SEQ_LEN
           else np.concatenate([np.full(SEQ_LEN - n, vals[0], np.float32), vals]))
    seq = torch.from_numpy(raw).unsqueeze(0).to(DEVICE)
    meta = torch.tensor([[lid, min(n,50)/50.0, float(ANCHORS_f[valid[-1]])/10000.0]], device=DEVICE)
    lid_t = torch.tensor([lid], dtype=torch.long, device=DEVICE)
    lv = torch.tensor([float(raw[-1])], device=DEVICE)
    with torch.no_grad():
        delta = torch.stack([m(seq, lid_t, meta) for m in cnn_models]).mean(0)
    cnn_pmf = truncnorm_pmf_batch(lv + delta, torch.full_like(lv, best_sigma))[0].cpu().numpy()
    cnn_pmfs_eval[i] = cnn_pmf

    # PFN prediction
    n_ctx = min(n, MAX_CONTEXT)
    ctx_a = torch.zeros(1, MAX_CONTEXT, device=DEVICE)
    ctx_v = torch.zeros(1, MAX_CONTEXT, device=DEVICE)
    ctx_a[0, :n_ctx] = torch.from_numpy(LOG_ANCHORS_NORM[valid[-n_ctx:]].copy())
    ctx_v[0, :n_ctx] = torch.from_numpy(vals[-n_ctx:].copy())
    q_a = torch.tensor([[float(LOG_ANCHORS_NORM[target_idx])]], device=DEVICE)
    lid_pfn = torch.tensor([lid], dtype=torch.long, device=DEVICE)
    with torch.no_grad():
        logits = pfn_model(ctx_a, ctx_v, q_a, lid_pfn)
        pfn_pmf = bar_criterion.pmf(logits)[0].cpu().numpy()
    pfn_pmfs_eval[i] = pfn_pmf

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Submission 1: CNN only
out1 = os.path.join(OUTPUT_DIR, f"exp054_cnn_ens{N_ENS}_s{best_sigma:.3f}.csv")
df1 = pd.DataFrame(cnn_pmfs_eval, columns=[f"bin_{i}" for i in range(N_BINS)])
df1.insert(0, "id", np.arange(n_eval))
df1.to_csv(out1, index=False)
print(f"  Saved CNN-only: {out1}")

# Submission 2: PFN only
out2 = os.path.join(OUTPUT_DIR, "exp054_pfn_standalone.csv")
df2 = pd.DataFrame(pfn_pmfs_eval, columns=[f"bin_{i}" for i in range(N_BINS)])
df2.insert(0, "id", np.arange(n_eval))
df2.to_csv(out2, index=False)
print(f"  Saved PFN-only: {out2}")

# Submission 3: Blended
if best_alpha < 1.0:
    cnn_t = torch.from_numpy(cnn_pmfs_eval).clamp(min=1e-10)
    pfn_t = torch.from_numpy(pfn_pmfs_eval).clamp(min=1e-10)
    log_ens = best_alpha * torch.log(cnn_t) + (1 - best_alpha) * torch.log(pfn_t)
    ens = torch.exp(log_ens - log_ens.max(dim=1, keepdim=True)[0])
    ens = (ens / ens.sum(dim=1, keepdim=True)).numpy()
    out3 = os.path.join(OUTPUT_DIR, f"exp054_blend_a{best_alpha:.2f}.csv")
    df3 = pd.DataFrame(ens, columns=[f"bin_{i}" for i in range(N_BINS)])
    df3.insert(0, "id", np.arange(n_eval))
    df3.to_csv(out3, index=False)
    print(f"  Saved blended: {out3}")

# Save weights
torch.save({
    "cnn_states": cnn_states, "cnn_sigma": best_sigma, "cnn_seeds": CNN_SEEDS,
    "pfn_state": best_pfn_state, "blend_alpha": best_alpha,
    "cnn_cal_nll": best_cnn_nll, "pfn_cal_nll": best_pfn_nll, "blend_cal_nll": best_blend_nll,
}, os.path.join(OUTPUT_DIR, "exp054_combined.pt"))

print(f"\n{'='*60}")
print("FINAL SUMMARY")
print(f"{'='*60}")
print(f"  CNN {N_ENS}-model ensemble:  cal NLL = {best_cnn_nll:.3f}  (σ={best_sigma:.3f})")
print(f"  Custom PFN standalone:  cal NLL = {best_pfn_nll:.3f}")
print(f"  Blended (α={best_alpha:.2f}):      cal NLL = {best_blend_nll:.3f}  ({best_blend_nll-best_cnn_nll:+.3f})")
print(f"\nTotal time: {time.time()-t0:.1f}s")
print(f"\nSubmit the best CSV to Kaggle!")
