"""
KAGGLE NOTEBOOK: 10-seed mu-weighted CNN ensemble.
Self-contained — no external imports needed except h5py, torch, numpy, pandas.

Upload to Kaggle as a notebook, attach the competition dataset.
Expected runtime: ~30 min on T4 GPU, ~80 min on P100.
Expected Kaggle NLL: ~3.75-3.79 (improvement over 3.793 baseline)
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
N_ENS = 10
SEEDS = [0, 7, 14, 21, 28, 35, 42, 49, 56, 63]
SEQ_LEN = 50
N_BINS = 1000
ANCHORS = np.ceil(16 * 2 ** (np.arange(137) / 8)).astype(int)
ANCHORS_f = ANCHORS.astype(np.float32)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BIN_EDGES_T = torch.linspace(0, 1, N_BINS + 1, device=DEVICE)

# ── Adjust these paths for Kaggle vs local ────────────────────────────────
# On Kaggle: /kaggle/input/lcdb-learning-curves-data/
# Locally: current directory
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
print(f"Train: {TRAIN_PATH}")
print(f"Eval: {EVAL_PATH}")

# ══════════════════════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════════════════════
def load_hdf5(path):
    with h5py.File(path, "r") as f:
        data = f["error rate"][:]
        learner = f["learner"][:].flatten()
    return data, learner

print("Loading data...")
data, learner = load_hdf5(TRAIN_PATH)
print(f"  Train: {data.shape}")

# ══════════════════════════════════════════════════════════════════════════
# TRAIN/CAL SPLIT (use ALL data, cal only for sigma tuning)
# ══════════════════════════════════════════════════════════════════════════
rng = np.random.default_rng(42)
train_idx, cal_idx = [], []
for lid in range(12):
    mask = np.where(learner == lid)[0]; perm = rng.permutation(mask)
    n = len(perm); nc = int(n * 0.10)  # 10% cal, 90% train (more data for training)
    cal_idx.extend(perm[:nc]); train_idx.extend(perm[nc:])
train_idx, cal_idx = np.array(train_idx), np.array(cal_idx)
print(f"  Train split: {len(train_idx)}, Cal split: {len(cal_idx)}")

# ══════════════════════════════════════════════════════════════════════════
# BUILD TRAINING EXAMPLES
# ══════════════════════════════════════════════════════════════════════════
def build_examples(curve_indices, multi_truncate=True):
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

print("Building datasets...")
tr_s, tr_m, tr_lv, tr_td = build_examples(train_idx, True)
ca_s, ca_m, ca_lv, ca_td = build_examples(cal_idx, False)
print(f"  Train examples: {len(tr_td)}, Cal examples: {len(ca_td)}")

# ── Mu-weights: upweight high-error-rate samples ─────────────────────────
tr_yt = tr_lv + tr_td
w_mu = np.ones(len(tr_yt), np.float32)
w_mu[tr_yt > 0.2] = 2.0
w_mu[tr_yt > 0.4] = 3.0
w_mu /= w_mu.mean()
print(f"  Mu-weights: mean={w_mu.mean():.3f}, >0.2: {(tr_yt>0.2).sum()}, >0.4: {(tr_yt>0.4).sum()}")

# ── Move to GPU ──────────────────────────────────────────────────────────
def to_gpu(*a): return [torch.from_numpy(x).to(DEVICE) for x in a]
tr_s_g, tr_m_g, tr_td_g, tr_lv_g = to_gpu(tr_s, tr_m, tr_td, tr_lv)
tr_l_g = tr_m_g[:,0].long()
w_mu_g = torch.from_numpy(w_mu).to(DEVICE)
ca_s_g, ca_m_g, ca_lv_g = to_gpu(ca_s, ca_m, ca_lv)
ca_l_g = ca_m_g[:,0].long()
ca_yt_g = ca_lv_g + torch.from_numpy(ca_td).to(DEVICE)

# ══════════════════════════════════════════════════════════════════════════
# MODEL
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
# PMF FUNCTIONS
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
    if not isinstance(targets, torch.Tensor):
        targets = torch.from_numpy(targets).to(DEVICE)
    bin_idx = (targets * N_BINS).long().clamp(0, N_BINS - 1)
    probs = pmfs[torch.arange(len(targets), device=DEVICE), bin_idx]
    nlls = -torch.log(probs)
    return nlls.median().item(), nlls.mean().item(), nlls

# ══════════════════════════════════════════════════════════════════════════
# TRAINING LOOP
# ══════════════════════════════════════════════════════════════════════════
def train_one(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    mdl = CurveNet().to(DEVICE)
    dl = DataLoader(TensorDataset(tr_s_g, tr_l_g, tr_m_g, tr_td_g, w_mu_g),
                    batch_size=8192, shuffle=True, generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, epochs=40,
                                              steps_per_epoch=len(dl), pct_start=0.1)
    scaler = torch.amp.GradScaler()
    best_mae = 999; best_st = None; no_imp = 0

    for epoch in range(40):
        mdl.train()
        for sb, lb, mb, td_b, wb in dl:
            with torch.amp.autocast(device_type="cuda"):
                pred = mdl(sb, lb, mb)
                per_sample = nn.functional.huber_loss(pred, td_b, delta=0.03, reduction='none')
                loss = (wb * per_sample).mean()
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step()

        mdl.eval()
        with torch.no_grad():
            mae = torch.abs(ca_lv_g + mdl(ca_s_g, ca_l_g, ca_m_g) - ca_yt_g).mean().item()
        if mae < best_mae:
            best_mae = mae; best_st = {k: v.clone() for k, v in mdl.state_dict().items()}; no_imp = 0
        else:
            no_imp += 1
        if no_imp >= 8: break

    mdl.load_state_dict(best_st); mdl.eval()
    return mdl, best_mae

# ── Train all seeds ──────────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"Training {N_ENS} mu-weighted models")
print(f"{'='*60}")

models = []
states = []
for i, seed in enumerate(SEEDS):
    ts = time.time()
    mdl, mae = train_one(seed)
    models.append(mdl)
    states.append({k: v.cpu() for k, v in mdl.state_dict().items()})
    print(f"  Model {i+1}/{N_ENS} (seed={seed}): MAE={mae:.4f}  ({time.time()-ts:.0f}s)")

# ══════════════════════════════════════════════════════════════════════════
# CALIBRATE SIGMA ON CAL SET
# ══════════════════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print("Calibrating sigma on cal set")
print(f"{'='*60}")

with torch.no_grad():
    ca_delta_ens = torch.stack([m(ca_s_g, ca_l_g, ca_m_g) for m in models]).mean(0)
ca_mu_ens = ca_lv_g + ca_delta_ens

best_sigma, best_nll = 0.011, 999
for s_int in range(5, 35):
    s = s_int / 1000.0
    pmfs = truncnorm_pmf_batch(ca_mu_ens, torch.full_like(ca_mu_ens, s))
    nll, _, _ = compute_nll(pmfs, ca_yt_g)
    if nll < best_nll:
        best_nll = nll; best_sigma = s
    if s_int % 5 == 0:
        print(f"  σ={s:.3f}: cal NLL={nll:.3f}")

print(f"\n  Best sigma: {best_sigma:.3f} (cal NLL={best_nll:.3f})")

# ══════════════════════════════════════════════════════════════════════════
# GENERATE SUBMISSION
# ══════════════════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print("Generating submission")
print(f"{'='*60}")

eval_data, eval_learner = load_hdf5(EVAL_PATH)
n_eval = len(eval_data)
sub_pmfs = np.zeros((n_eval, N_BINS), dtype=np.float32)

for i in range(n_eval):
    curve = eval_data[i]
    valid = np.where(~np.isnan(curve))[0]
    lid = int(eval_learner[i])

    if len(valid) < 1:
        sub_pmfs[i] = np.ones(N_BINS) / N_BINS
        continue

    vals = curve[valid].astype(np.float32)
    n = len(vals)
    raw = (vals[-SEQ_LEN:] if n >= SEQ_LEN
           else np.concatenate([np.full(SEQ_LEN - n, vals[0], np.float32), vals]))

    seq = torch.from_numpy(raw).unsqueeze(0).to(DEVICE)
    meta = torch.tensor(
        [[lid, min(n, 50) / 50.0, float(ANCHORS_f[valid[-1]]) / 10000.0]],
        device=DEVICE
    )
    lid_t = torch.tensor([lid], dtype=torch.long, device=DEVICE)
    lv = torch.tensor([float(raw[-1])], device=DEVICE)

    with torch.no_grad():
        delta = torch.stack([m(seq, lid_t, meta) for m in models]).mean(0)
    pmf = truncnorm_pmf_batch(lv + delta, torch.full_like(lv, best_sigma))[0].cpu().numpy()
    sub_pmfs[i] = pmf

# Save submission
os.makedirs(OUTPUT_DIR, exist_ok=True)
out_path = os.path.join(OUTPUT_DIR, f"exp050_muweight_ens{N_ENS}_s{best_sigma:.3f}.csv")
df = pd.DataFrame(sub_pmfs, columns=[f"bin_{i}" for i in range(N_BINS)])
df.insert(0, "id", np.arange(n_eval))
df.to_csv(out_path, index=False)
print(f"Saved {out_path}")
print(f"  Shape: {df.shape}, row sums: [{sub_pmfs.sum(1).min():.4f}, {sub_pmfs.sum(1).max():.4f}]")

# Also save weights for later use
weights_path = os.path.join(OUTPUT_DIR, "exp050_ensemble.pt")
torch.save({
    "states": states,
    "sigma": best_sigma,
    "cal_nll": best_nll,
    "seeds": SEEDS,
    "technique": "mu-weight (>0.2: 2x, >0.4: 3x)",
}, weights_path)
print(f"Saved weights to {weights_path}")

print(f"\nTotal time: {time.time()-t0:.1f}s")
print(f"\nDone! Submit {out_path} to Kaggle.")
