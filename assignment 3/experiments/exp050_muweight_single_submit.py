"""EXP-050: Single mu-weighted model → Kaggle submission.
Quick validation: does mu-weighting beat baseline single model on Kaggle?
Baseline single model (exp011): Kaggle 3.895
"""
import sys, time
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from src.data import load_train, load_eval, get_observed, ANCHORS, N_BINS
from src.fast_knn import truncnorm_pmf_batch, compute_nll, DEVICE
from src.submit import make_submission
from pathlib import Path

t0 = time.time()
SEQ_LEN = 50; ANCHORS_f = ANCHORS.astype(np.float32)
data, learner = load_train()

# Full train (no test holdout — this is for submission)
# Keep small cal set for sigma tuning only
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

# Train single model
print("\nTraining mu-weighted model (seed=0)...")
ts = time.time()
torch.manual_seed(0); np.random.seed(0)
mdl = CurveNet().to(DEVICE)
dl = DataLoader(TensorDataset(tr_s_g, tr_l_g, tr_m_g, tr_td_g, w_mu_g),
                batch_size=8192, shuffle=True, generator=torch.Generator().manual_seed(0))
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
            per_sample = nn.functional.huber_loss(pred, td_b, delta=0.03, reduction='none')
            loss = (wb * per_sample).mean()
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
        scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sch.step()
    mdl.eval()
    with torch.no_grad():
        mae=torch.abs(ca_lv_g+mdl(ca_s_g,ca_l_g,ca_m_g)-ca_yt_g).mean().item()
    if mae<best_mae: best_mae=mae;best_st={k:v.clone() for k,v in mdl.state_dict().items()};no_imp=0
    else: no_imp+=1
    if no_imp>=8: print(f"  Early stop at epoch {epoch+1}"); break
mdl.load_state_dict(best_st); mdl.eval()
print(f"  Training done: MAE={best_mae:.4f}  ({time.time()-ts:.0f}s)")

# Calibrate sigma
print("\nCalibrating sigma...")
with torch.no_grad():
    ca_mu = ca_lv_g + mdl(ca_s_g, ca_l_g, ca_m_g)
best_sigma, best_nll = 0.011, 999
for s_int in range(5, 35):
    s = s_int / 1000.0
    pmfs = truncnorm_pmf_batch(ca_mu, torch.full_like(ca_mu, s))
    nll, _, _ = compute_nll(pmfs, ca_yt_g)
    if nll < best_nll: best_nll = nll; best_sigma = s
print(f"  Best sigma: {best_sigma:.3f} (cal NLL={best_nll:.3f})")

# Generate submission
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
        delta = mdl(seq, lid_t, meta)
    pmf = truncnorm_pmf_batch(lv + delta, torch.full_like(lv, best_sigma))[0].cpu().numpy()
    sub_pmfs[i] = pmf

OUT_DIR = Path("submissions"); OUT_DIR.mkdir(exist_ok=True)
out_path = OUT_DIR / f"exp050_muweight_single_s{best_sigma:.3f}.csv"
make_submission(sub_pmfs, out_path)

# Save model
torch.save({"state": mdl.state_dict(), "sigma": best_sigma, "cal_nll": best_nll},
           "experiments/exp050_muweight_single.pt")

print(f"\nTotal time: {time.time()-t0:.1f}s")
print(f"\nBaseline single model (exp011): Kaggle 3.895")
print(f"Submit {out_path} to compare.")
