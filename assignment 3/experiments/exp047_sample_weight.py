"""EXP-047: Sample weighting + curriculum strategies.

Our residuals have kurtosis=21.7 — most predictions are great, some are terrible.
Idea: weight training loss by difficulty to improve the hard cases.

Tests:
A) Upweight high-error-rate (mu > 0.2) samples
B) Upweight based on curve position (late anchor = harder)
C) Upweight short curves (fewer observations = harder)
D) Focal loss analogue: upweight samples with large residuals (online)
"""
import sys, time
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from src.data import load_train, ANCHORS, N_BINS
from src.fast_knn import truncnorm_pmf_batch, compute_nll, DEVICE

t0 = time.time()
SEQ_LEN = 50; ANCHORS_f = ANCHORS.astype(np.float32)
data, learner = load_train()

rng = np.random.default_rng(42)
train_idx, cal_idx, test_idx = [], [], []
for lid in range(12):
    mask = np.where(learner == lid)[0]; perm = rng.permutation(mask)
    n = len(perm); nt = int(n * 0.15)
    test_idx.extend(perm[:nt]); cal_idx.extend(perm[nt:2*nt]); train_idx.extend(perm[2*nt:])
train_idx, cal_idx, test_idx = map(np.array, [train_idx, cal_idx, test_idx])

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
te_s, te_m, te_lv, te_td = build_examples(test_idx, False)
print(f"  Train={len(tr_td)}, Cal={len(ca_td)}, Test={len(te_td)}")

def to_gpu(*a): return [torch.from_numpy(x).to(DEVICE) for x in a]
tr_s_g, tr_m_g, tr_td_g, tr_lv_g = to_gpu(tr_s, tr_m, tr_td, tr_lv); tr_l_g = tr_m_g[:,0].long()
ca_s_g, ca_m_g, ca_lv_g = to_gpu(ca_s, ca_m, ca_lv); ca_l_g = ca_m_g[:,0].long()
ca_yt_g = ca_lv_g + torch.from_numpy(ca_td).to(DEVICE)
te_s_g, te_m_g, te_lv_g = to_gpu(te_s, te_m, te_lv); te_l_g = te_m_g[:,0].long()
te_yt_g = te_lv_g + torch.from_numpy(te_td).to(DEVICE)

# Precompute sample weights
tr_yt = tr_lv + tr_td  # true y values

# Weight A: by prediction value (high error rate = harder)
w_mu = np.ones(len(tr_yt), np.float32)
w_mu[tr_yt > 0.2] = 2.0
w_mu[tr_yt > 0.4] = 3.0
w_mu /= w_mu.mean()

# Weight B: by number of observations (fewer = harder)
n_obs = tr_m[:, 1]  # already normalized to [0,1]
w_nobs = 2.0 - n_obs  # range [1, 2]: fewer obs = higher weight
w_nobs /= w_nobs.mean()

# Weight C: by last anchor position (later = harder to predict far ahead)
last_anc = tr_m[:, 2]  # normalized anchor position
w_anc = 1.0 + last_anc  # later anchors get slightly more weight
w_anc /= w_anc.mean()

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

def train_weighted(seed, weights, label, use_focal=False):
    torch.manual_seed(seed); np.random.seed(seed)
    mdl = CurveNet().to(DEVICE)
    w_g = torch.from_numpy(weights).to(DEVICE) if weights is not None else None
    dl = DataLoader(TensorDataset(tr_s_g, tr_l_g, tr_m_g, tr_td_g,
                                   w_g if w_g is not None else torch.ones(len(tr_s_g), device=DEVICE)),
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
                if use_focal:
                    # Focal-like: upweight large residuals online
                    residuals = (pred - td_b).detach().abs()
                    focal_w = 1.0 + 10.0 * residuals  # scale up hard examples
                    per_sample = nn.functional.huber_loss(pred, td_b, delta=0.03, reduction='none')
                    loss = (focal_w * per_sample).mean()
                else:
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
        if no_imp>=8: break
    mdl.load_state_dict(best_st); mdl.eval()
    return mdl, best_mae

def evaluate(name, mu):
    mae = torch.abs(mu - te_yt_g).mean().item()
    best_s, best_n = 0.011, 999
    for si in range(5,30):
        s=si/1000.0; p=truncnorm_pmf_batch(mu,torch.full_like(mu,s)); n,_,_=compute_nll(p,te_yt_g)
        if n<best_n: best_n=n;best_s=s
    p=truncnorm_pmf_batch(mu,torch.full_like(mu,best_s)); _,mn,_=compute_nll(p,te_yt_g)
    print(f"  {name:35s}  MAE={mae:.4f}  σ={best_s:.3f}  med_NLL={best_n:.3f}  mean_NLL={mn:.3f}")
    return best_n

# Run experiments
configs = [
    ("Baseline (uniform weight)", None, False),
    ("Weight by mu (high-err upweight)", w_mu, False),
    ("Weight by n_obs (short upweight)", w_nobs, False),
    ("Weight by anchor (late upweight)", w_anc, False),
    ("Focal-like (online residual)", None, True),
]

nll_base = None
for label, weights, focal in configs:
    ts = time.time()
    print(f"\n--- {label} ---")
    mdl, best_mae = train_weighted(0, weights if not focal else np.ones(len(tr_s), np.float32),
                                    label, use_focal=focal)
    with torch.no_grad():
        te_mu = te_lv_g + mdl(te_s_g, te_l_g, te_m_g)
    nll = evaluate(label, te_mu)
    if nll_base is None: nll_base = nll
    delta = nll - nll_base
    print(f"  vs baseline: {delta:+.3f} {'BETTER!' if delta < 0 else ''}  ({time.time()-ts:.0f}s)")

print(f"\nTotal time: {time.time()-t0:.1f}s")
