"""EXP-051: 10-seed mu-weighted CNN ensemble → Kaggle submission.

Goal: Combine the best single-model technique (mu-weighting, -0.097 NLL)
with the best ensemble strategy (10 seeds, EXP-037 got 3.793).
Expected: should beat 3.793 since each individual model is better.

Also generates a second submission with mu-weight + Huber δ=0.02 (EXP-049B finding).
"""
import sys, time
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from src.data import load_train, load_eval, ANCHORS, N_BINS
from src.fast_knn import truncnorm_pmf_batch, compute_nll, DEVICE
from src.submit import make_submission
from pathlib import Path

t0 = time.time()
SEQ_LEN = 50; ANCHORS_f = ANCHORS.astype(np.float32)
data, learner = load_train()

# 90% train / 10% cal (for sigma tuning)
rng = np.random.default_rng(42)
train_idx, cal_idx = [], []
for lid in range(12):
    mask = np.where(learner == lid)[0]; perm = rng.permutation(mask)
    n = len(perm); nc = int(n * 0.10)
    cal_idx.extend(perm[:nc]); train_idx.extend(perm[nc:])
train_idx, cal_idx = np.array(train_idx), np.array(cal_idx)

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
print(f"  Train={len(tr_td)}, Cal={len(ca_td)}")

# Mu-weights
tr_yt = tr_lv + tr_td
w_mu = np.ones(len(tr_yt), np.float32)
w_mu[tr_yt > 0.2] = 2.0
w_mu[tr_yt > 0.4] = 3.0
w_mu /= w_mu.mean()

def to_gpu(*a): return [torch.from_numpy(x).to(DEVICE) for x in a]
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

def train_model(seed, huber_delta=0.03):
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
        if no_imp>=8: break
    mdl.load_state_dict(best_st); mdl.eval()
    return mdl, best_mae

# ══════════════════════════════════════════════════════════════════════════
# Train 10 mu-weighted models (Huber δ=0.03, standard)
# ══════════════════════════════════════════════════════════════════════════
N_SEEDS = 10
models = []
print(f"\n{'='*60}")
print(f"Training {N_SEEDS} mu-weighted models (Huber δ=0.03)")
print(f"{'='*60}")
for seed in range(N_SEEDS):
    ts = time.time()
    mdl, mae = train_model(seed, huber_delta=0.03)
    models.append(mdl)
    print(f"  Seed {seed}: MAE={mae:.5f}  ({time.time()-ts:.0f}s)")

# Ensemble prediction on cal set
print("\nCalibrating sigma on cal set...")
with torch.no_grad():
    preds = torch.stack([m(ca_s_g, ca_l_g, ca_m_g) for m in models])
    ens_delta = preds.mean(dim=0)
    ca_mu = ca_lv_g + ens_delta

best_sigma, best_nll = 0.011, 999
for s_int in range(5, 35):
    s = s_int / 1000.0
    pmfs = truncnorm_pmf_batch(ca_mu, torch.full_like(ca_mu, s))
    nll, _, _ = compute_nll(pmfs, ca_yt_g)
    if nll < best_nll: best_nll = nll; best_sigma = s
print(f"  Best sigma: {best_sigma:.3f} (cal NLL={best_nll:.3f})")

# ══════════════════════════════════════════════════════════════════════════
# Generate submission
# ══════════════════════════════════════════════════════════════════════════
print("\nGenerating submission...")
eval_data, eval_learner = load_eval()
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
    meta = torch.tensor([[lid, min(n,50)/50.0, float(ANCHORS_f[valid[-1]])/10000.0]], device=DEVICE)
    lid_t = torch.tensor([lid], dtype=torch.long, device=DEVICE)
    lv = torch.tensor([float(raw[-1])], device=DEVICE)
    with torch.no_grad():
        deltas = torch.stack([m(seq, lid_t, meta) for m in models])
        ens_d = deltas.mean(dim=0)
    pmf = truncnorm_pmf_batch(lv + ens_d, torch.full_like(lv, best_sigma))[0].cpu().numpy()
    sub_pmfs[i] = pmf

OUT_DIR = Path("submissions"); OUT_DIR.mkdir(exist_ok=True)
out_path = OUT_DIR / f"exp051_muweight_ens{N_SEEDS}_s{best_sigma:.3f}.csv"
make_submission(sub_pmfs, out_path)

# Save all models
for i, m in enumerate(models):
    torch.save(m.state_dict(), f"experiments/exp051_seed{i}.pt")

print(f"\n{'='*60}")
print(f"SUBMISSION A: {out_path}")
print(f"  {N_SEEDS}-seed mu-weighted ensemble, σ={best_sigma:.3f}")
print(f"  Cal NLL: {best_nll:.3f}")
print(f"  Compare: EXP-037 (no mu-weight, 10 seeds) = Kaggle 3.793")
print(f"{'='*60}")

# ══════════════════════════════════════════════════════════════════════════
# BONUS: Also train 10 models with Huber δ=0.02 + mu-weight
# (EXP-049B showed δ=0.02 is better than δ=0.03 for single model)
# ══════════════════════════════════════════════════════════════════════════
models_B = []
print(f"\n{'='*60}")
print(f"Training {N_SEEDS} mu-weighted models (Huber δ=0.02)")
print(f"{'='*60}")
for seed in range(N_SEEDS):
    ts = time.time()
    mdl, mae = train_model(seed, huber_delta=0.02)
    models_B.append(mdl)
    print(f"  Seed {seed}: MAE={mae:.5f}  ({time.time()-ts:.0f}s)")

# Calibrate
with torch.no_grad():
    preds_B = torch.stack([m(ca_s_g, ca_l_g, ca_m_g) for m in models_B])
    ens_delta_B = preds_B.mean(dim=0)
    ca_mu_B = ca_lv_g + ens_delta_B

best_sigma_B, best_nll_B = 0.011, 999
for s_int in range(5, 35):
    s = s_int / 1000.0
    pmfs = truncnorm_pmf_batch(ca_mu_B, torch.full_like(ca_mu_B, s))
    nll, _, _ = compute_nll(pmfs, ca_yt_g)
    if nll < best_nll_B: best_nll_B = nll; best_sigma_B = s
print(f"  Best sigma: {best_sigma_B:.3f} (cal NLL={best_nll_B:.3f})")

# Generate second submission
sub_pmfs_B = np.zeros((n_eval, N_BINS), dtype=np.float32)
for i in range(n_eval):
    curve = eval_data[i]
    valid = np.where(~np.isnan(curve))[0]
    lid = int(eval_learner[i])
    if len(valid) < 1:
        sub_pmfs_B[i] = np.ones(N_BINS) / N_BINS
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
        deltas = torch.stack([m(seq, lid_t, meta) for m in models_B])
        ens_d = deltas.mean(dim=0)
    pmf = truncnorm_pmf_batch(lv + ens_d, torch.full_like(lv, best_sigma_B))[0].cpu().numpy()
    sub_pmfs_B[i] = pmf

out_path_B = OUT_DIR / f"exp051B_muweight_d02_ens{N_SEEDS}_s{best_sigma_B:.3f}.csv"
make_submission(sub_pmfs_B, out_path_B)

for i, m in enumerate(models_B):
    torch.save(m.state_dict(), f"experiments/exp051B_seed{i}.pt")

print(f"\n{'='*60}")
print(f"SUBMISSION B: {out_path_B}")
print(f"  {N_SEEDS}-seed mu-weighted ensemble, Huber δ=0.02, σ={best_sigma_B:.3f}")
print(f"  Cal NLL: {best_nll_B:.3f}")
print(f"{'='*60}")

print(f"\nTotal time: {time.time()-t0:.1f}s")
print(f"\nCompare to:")
print(f"  EXP-037 (10 seeds, no mu-weight, δ=0.03): Kaggle 3.793")
print(f"  EXP-050 (1 seed, mu-weight, δ=0.03):      Kaggle 3.886")
