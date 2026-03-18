"""
KAGGLE NOTEBOOK: EXP-055 — Ultimate mu-weighted CNN ensemble.

Drop PFN (hurts on Kaggle), maximize CNN models within 9h limit.
- 15 seeds: 10x Huber d=0.02 + 5x Huber d=0.03 (loss diversity)
- All mu-weighted (proven -0.097 per model)
- Time-budgeted: stops launching new models if time is tight
- Sweeps sigma on cal set

Previous best: EXP-054 CNN-only 10-seed = Kaggle 3.786
"""
import sys, time, os, gc
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import h5py
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
t0 = time.time()
TIME_LIMIT = 28800  # 8h hard limit (1h safety margin from 9h Kaggle limit)
MODEL_TIME_BUDGET = 2800  # don't start a new model if less than this left

# ==========================================================================
# CONFIG
# ==========================================================================
N_BINS = 1000
SEQ_LEN = 50
ANCHORS = np.ceil(16 * 2 ** (np.arange(137) / 8)).astype(int)
ANCHORS_f = ANCHORS.astype(np.float32)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BIN_EDGES_T = torch.linspace(0, 1, N_BINS + 1, device=DEVICE)

# 15 models: 10x Huber d=0.02 + 5x Huber d=0.03
MODEL_CONFIGS = (
    [(s, 0.02) for s in [0, 7, 14, 21, 28, 35, 42, 49, 56, 63]] +
    [(s, 0.03) for s in [100, 107, 114, 121, 128]]
)

# Data paths — handle both Kaggle dataset layouts
if os.path.exists("/kaggle/input"):
    # Try competition data first, then separate dataset
    candidates = [
        "/kaggle/input/lcdb-learning-curves-data",
        "/kaggle/input/lcdb-learning-curves-data",
    ]
    DATA_DIR = None
    for c in candidates:
        if os.path.exists(c):
            # Check if HDF5 files exist in this dir
            if os.path.exists(os.path.join(c, "LCDB11_ER_train.hdf5")):
                DATA_DIR = c
                break
    if DATA_DIR is None:
        # List what's actually available
        print("ERROR: Cannot find data. Available inputs:")
        for d in os.listdir("/kaggle/input"):
            full = os.path.join("/kaggle/input", d)
            print(f"  {full}/")
            if os.path.isdir(full):
                for f in os.listdir(full)[:10]:
                    print(f"    {f}")
        raise FileNotFoundError("LCDB11_ER_train.hdf5 not found in any input directory")
    TRAIN_PATH = os.path.join(DATA_DIR, "LCDB11_ER_train.hdf5")
    EVAL_PATH = os.path.join(DATA_DIR, "LCDB11_ER_eval.hdf5")
    OUTPUT_DIR = "/kaggle/working"
    print(f"Data: {DATA_DIR}")
else:
    TRAIN_PATH = "LCDB11_ER_train.hdf5"
    EVAL_PATH = "LCDB11_ER_eval.hdf5"
    OUTPUT_DIR = "submissions"

print(f"Device: {DEVICE}")
print(f"Models planned: {len(MODEL_CONFIGS)} (10x d=0.02 + 5x d=0.03)")

# ==========================================================================
# DATA LOADING
# ==========================================================================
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

# ==========================================================================
# HELPERS
# ==========================================================================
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

def time_left(): return TIME_LIMIT - (time.time() - t0)

# ==========================================================================
# BUILD DATASETS
# ==========================================================================
print(f"\n{'='*60}")
print("Building CNN datasets...")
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

# Free numpy arrays
del tr_s, tr_m, tr_lv, tr_td, ca_s, ca_m, ca_lv, ca_td, tr_yt, w_mu
gc.collect()

print(f"  Data prep done [{time.time()-t0:.0f}s]")

# ==========================================================================
# MODEL
# ==========================================================================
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

# ==========================================================================
# TRAINING
# ==========================================================================
print(f"\n{'='*60}")
print(f"Training {len(MODEL_CONFIGS)} mu-weighted CNN models")
print(f"{'='*60}")

def train_cnn(seed, huber_delta):
    torch.manual_seed(seed); np.random.seed(seed)
    mdl = CurveNet().to(DEVICE)
    dl = DataLoader(TensorDataset(tr_s_g, tr_l_g, tr_m_g, tr_td_g, w_mu_g),
                    batch_size=8192, shuffle=True, generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3, weight_decay=1e-3)
    max_ep = 30
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, epochs=max_ep,
                                              steps_per_epoch=len(dl), pct_start=0.1)
    scaler = torch.amp.GradScaler()
    best_mae=999; best_st=None; no_imp=0
    for epoch in range(max_ep):
        mdl.train()
        for sb, lb, mb, td_b, wb in dl:
            with torch.amp.autocast(device_type="cuda"):
                pred = mdl(sb, lb, mb)
                per_sample = nn.functional.huber_loss(pred, td_b, delta=huber_delta, reduction='none')
                loss = (wb * per_sample).mean()
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step()
        mdl.eval()
        with torch.no_grad():
            mae=torch.abs(ca_lv_g+mdl(ca_s_g,ca_l_g,ca_m_g)-ca_yt_g).mean().item()
        if mae<best_mae: best_mae=mae;best_st={k:v.clone() for k,v in mdl.state_dict().items()};no_imp=0
        else: no_imp+=1
        if no_imp>=6: break
    mdl.load_state_dict(best_st); mdl.eval()
    return mdl, best_mae

cnn_models = []
cnn_states = []
models_trained = 0

for i, (seed, delta) in enumerate(MODEL_CONFIGS):
    remaining = time_left()
    if remaining < MODEL_TIME_BUDGET:
        print(f"\n  TIME BUDGET: {remaining:.0f}s left, need {MODEL_TIME_BUDGET}s. Stopping at {models_trained} models.")
        break

    ts = time.time()
    mdl, mae = train_cnn(seed, delta)
    cnn_models.append(mdl)
    cnn_states.append({k:v.cpu() for k,v in mdl.state_dict().items()})
    models_trained += 1
    elapsed = time.time() - ts
    print(f"  CNN {models_trained}/{len(MODEL_CONFIGS)} (seed={seed}, d={delta}): "
          f"MAE={mae:.4f} ({elapsed:.0f}s) [{time.time()-t0:.0f}s total, {time_left():.0f}s left]")

print(f"\n  Trained {models_trained} models total")

# ==========================================================================
# CALIBRATE SIGMA
# ==========================================================================
print(f"\n{'='*60}")
print("Calibrating sigma")
print(f"{'='*60}")

with torch.no_grad():
    ca_cnn_delta = torch.stack([m(ca_s_g, ca_l_g, ca_m_g) for m in cnn_models]).mean(0)
    ca_cnn_mu = ca_lv_g + ca_cnn_delta

best_sigma, best_cnn_nll = 0.012, 999
for s_int in range(5, 35):
    s = s_int / 1000.0
    pmfs = truncnorm_pmf_batch(ca_cnn_mu, torch.full_like(ca_cnn_mu, s))
    nll, _ = compute_nll(pmfs, ca_yt_g)
    if nll < best_cnn_nll: best_cnn_nll = nll; best_sigma = s
print(f"  Best sigma: {best_sigma:.3f}, cal NLL: {best_cnn_nll:.3f}")

# Also try per-delta-group sigma (just report, don't use)
d02_models = [m for m, (_, d) in zip(cnn_models, MODEL_CONFIGS[:models_trained]) if d == 0.02]
d03_models = [m for m, (_, d) in zip(cnn_models, MODEL_CONFIGS[:models_trained]) if d == 0.03]
if d02_models and d03_models:
    with torch.no_grad():
        d02_mu = ca_lv_g + torch.stack([m(ca_s_g, ca_l_g, ca_m_g) for m in d02_models]).mean(0)
        d03_mu = ca_lv_g + torch.stack([m(ca_s_g, ca_l_g, ca_m_g) for m in d03_models]).mean(0)
    for label, mu in [("d=0.02 group", d02_mu), ("d=0.03 group", d03_mu)]:
        best_s, best_n = 0.012, 999
        for s_int in range(5, 35):
            s = s_int / 1000.0
            pmfs = truncnorm_pmf_batch(mu, torch.full_like(mu, s))
            n, _ = compute_nll(pmfs, ca_yt_g)
            if n < best_n: best_n = n; best_s = s
        print(f"  {label}: sigma={best_s:.3f}, cal NLL={best_n:.3f}")

# ==========================================================================
# GENERATE EVAL PREDICTIONS
# ==========================================================================
print(f"\n{'='*60}")
print("Generating eval predictions")
print(f"{'='*60}")

eval_data, eval_learner = load_hdf5(EVAL_PATH)
n_eval = len(eval_data)
print(f"  {n_eval} eval curves")

# Batch eval prediction for speed
cnn_pmfs_eval = np.zeros((n_eval, N_BINS), dtype=np.float32)

for i in range(n_eval):
    curve = eval_data[i]
    valid = np.where(~np.isnan(curve))[0]
    lid = int(eval_learner[i])

    if len(valid) < 1:
        cnn_pmfs_eval[i] = np.ones(N_BINS) / N_BINS
        continue

    vals = curve[valid].astype(np.float32)
    n = len(vals)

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

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Main submission: full ensemble
out1 = os.path.join(OUTPUT_DIR, f"exp055_cnn{models_trained}_s{best_sigma:.3f}.csv")
df1 = pd.DataFrame(cnn_pmfs_eval, columns=[f"bin_{i}" for i in range(N_BINS)])
df1.insert(0, "id", np.arange(n_eval))
df1.to_csv(out1, index=False)
print(f"  Saved: {out1}")

# Also save d=0.02-only submission (in case mixing hurts)
if d02_models and len(d02_models) < models_trained:
    d02_pmfs = np.zeros((n_eval, N_BINS), dtype=np.float32)
    for i in range(n_eval):
        curve = eval_data[i]
        valid = np.where(~np.isnan(curve))[0]
        lid = int(eval_learner[i])
        if len(valid) < 1:
            d02_pmfs[i] = np.ones(N_BINS) / N_BINS
            continue
        vals = curve[valid].astype(np.float32); n = len(vals)
        raw = (vals[-SEQ_LEN:] if n >= SEQ_LEN
               else np.concatenate([np.full(SEQ_LEN - n, vals[0], np.float32), vals]))
        seq = torch.from_numpy(raw).unsqueeze(0).to(DEVICE)
        meta = torch.tensor([[lid, min(n,50)/50.0, float(ANCHORS_f[valid[-1]])/10000.0]], device=DEVICE)
        lid_t = torch.tensor([lid], dtype=torch.long, device=DEVICE)
        lv = torch.tensor([float(raw[-1])], device=DEVICE)
        with torch.no_grad():
            delta = torch.stack([m(seq, lid_t, meta) for m in d02_models]).mean(0)
        d02_pmfs[i] = truncnorm_pmf_batch(lv + delta, torch.full_like(lv, best_sigma))[0].cpu().numpy()

    out2 = os.path.join(OUTPUT_DIR, f"exp055_d02only_{len(d02_models)}m_s{best_sigma:.3f}.csv")
    df2 = pd.DataFrame(d02_pmfs, columns=[f"bin_{i}" for i in range(N_BINS)])
    df2.insert(0, "id", np.arange(n_eval))
    df2.to_csv(out2, index=False)
    print(f"  Saved d=0.02 only: {out2}")

# Save weights for future use
torch.save({
    "cnn_states": cnn_states,
    "model_configs": MODEL_CONFIGS[:models_trained],
    "cnn_sigma": best_sigma,
    "cnn_cal_nll": best_cnn_nll,
    "models_trained": models_trained,
}, os.path.join(OUTPUT_DIR, "exp055_weights.pt"))

print(f"\n{'='*60}")
print("FINAL SUMMARY")
print(f"{'='*60}")
print(f"  Models trained: {models_trained}/{len(MODEL_CONFIGS)}")
d02_count = sum(1 for _, d in MODEL_CONFIGS[:models_trained] if d == 0.02)
d03_count = sum(1 for _, d in MODEL_CONFIGS[:models_trained] if d == 0.03)
print(f"    d=0.02: {d02_count}, d=0.03: {d03_count}")
print(f"  Best sigma: {best_sigma:.3f}")
print(f"  Cal NLL (full ensemble): {best_cnn_nll:.3f}")
print(f"\nTotal time: {time.time()-t0:.1f}s ({(time.time()-t0)/3600:.1f}h)")
print(f"\nPrevious best: Kaggle 3.786 (EXP-054, 10-seed d=0.02)")
print(f"Submit exp055_cnn{models_trained}_s{best_sigma:.3f}.csv to Kaggle!")
