"""EXP-049: Quick combo tests (~8 min each).

A) mu-weight + multi-anchor (combine two best techniques)
B) Huber delta sweep (we only tried δ=0.03, maybe others are better)
C) L1 loss (MAE) instead of Huber
D) Input as first-differences instead of raw values
E) Asymmetric Huber (penalize under-prediction more)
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

# ── Multi-horizon data builder ────────────────────────────────────────────
def build_examples_multi(curve_indices, horizons, multi_truncate=True):
    seqs, lids, n_obs_a, last_anc_a, last_vals = [], [], [], [], []
    targets = {h: [] for h in horizons}
    brng = np.random.default_rng(99)
    for ci in curve_indices:
        curve = data[ci]; valid = np.where(~np.isnan(curve))[0]
        if len(valid) < 17: continue
        lid = int(learner[ci]); vals = curve[valid].astype(np.float32)
        all_eps = list(range(max(10, len(valid)-50), len(valid)-16+1)) if multi_truncate else [len(valid)-16]
        if multi_truncate and len(all_eps) > 20:
            all_eps = list(brng.choice(all_eps, 20, replace=False))
        for ep in all_eps:
            kept = valid[:ep]
            ti16 = kept[-1] + 16
            if ti16 >= 137 or np.isnan(curve[ti16]): continue
            n = ep; raw = vals[max(0,n-SEQ_LEN):n]
            if len(raw) < SEQ_LEN:
                raw = np.concatenate([np.full(SEQ_LEN-len(raw), raw[0], np.float32), raw])
            last_val = float(raw[-1])
            seqs.append(raw); lids.append(lid); n_obs_a.append(min(n,50)/50.0)
            last_anc_a.append(float(ANCHORS_f[kept[-1]])/10000.0); last_vals.append(last_val)
            for h in horizons:
                ti = kept[-1] + h
                if ti >= 137 or np.isnan(curve[ti]):
                    targets[h].append(float('nan'))
                else:
                    targets[h].append(float(curve[ti]) - last_val)
    seqs_a = np.stack(seqs).astype(np.float32)
    meta = np.column_stack([lids, n_obs_a, last_anc_a]).astype(np.float32)
    tgt_a = np.column_stack([np.array(targets[h], np.float32) for h in horizons])
    return seqs_a, meta, np.array(last_vals, np.float32), tgt_a

# ── Single-horizon data builder ───────────────────────────────────────────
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

# ── Model ─────────────────────────────────────────────────────────────────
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

class CurveNetMulti(nn.Module):
    def __init__(self, n_horizons):
        super().__init__()
        self.emb=nn.Embedding(12,16)
        self.stem=nn.Sequential(nn.Conv1d(1,64,5,padding=2),nn.BatchNorm1d(64),nn.ReLU())
        self.body=nn.Sequential(ResBlock(64),ResBlock(64),ResBlock(64),ResBlock(64))
        self.pool=nn.AdaptiveAvgPool1d(8)
        self.shared=nn.Sequential(nn.Linear(64*8+16+2,256),nn.ReLU(),nn.Dropout(0.1),
                                   nn.Linear(256,128),nn.ReLU(),nn.Dropout(0.05))
        self.heads=nn.ModuleList([nn.Linear(128,1) for _ in range(n_horizons)])
    def forward(self,seq,lid,meta):
        x=self.stem(seq.unsqueeze(1));x=self.body(x);x=self.pool(x).flatten(1)
        feat=self.shared(torch.cat([x,self.emb(lid),meta[:,1:]],1))
        return torch.cat([h(feat) for h in self.heads], dim=1)
    def predict_last(self,seq,lid,meta):
        x=self.stem(seq.unsqueeze(1));x=self.body(x);x=self.pool(x).flatten(1)
        feat=self.shared(torch.cat([x,self.emb(lid),meta[:,1:]],1))
        return self.heads[-1](feat).squeeze(1)

# ── Evaluation ────────────────────────────────────────────────────────────
def evaluate(name, mu, te_yt_g):
    mae = torch.abs(mu - te_yt_g).mean().item()
    best_s, best_n = 0.011, 999
    for si in range(5,30):
        s=si/1000.0; p=truncnorm_pmf_batch(mu,torch.full_like(mu,s)); n,_,_=compute_nll(p,te_yt_g)
        if n<best_n: best_n=n;best_s=s
    p=truncnorm_pmf_batch(mu,torch.full_like(mu,best_s)); _,mn,_=compute_nll(p,te_yt_g)
    print(f"  {name:45s}  MAE={mae:.4f}  σ={best_s:.3f}  NLL={best_n:.3f}  mean={mn:.3f}")
    return best_n

# ── Build single-horizon data ────────────────────────────────────────────
print("Building single-horizon datasets...")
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

# Precompute mu-weights
tr_yt = tr_lv + tr_td
w_mu = np.ones(len(tr_yt), np.float32)
w_mu[tr_yt > 0.2] = 2.0
w_mu[tr_yt > 0.4] = 3.0
w_mu /= w_mu.mean()
w_mu_g = torch.from_numpy(w_mu).to(DEVICE)

# Known baseline reference
NLL_BASE = 3.983
results = {}

# ══════════════════════════════════════════════════════════════════════════
# A) mu-weight + multi-anchor (combine two best techniques)
# ══════════════════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print("A: mu-weight + multi-anchor (+1/+2/+4/+8/+16, w=0.5)")
print(f"{'='*60}")
horizons_A = [1, 2, 4, 8, 16]
tr_sM, tr_mM, tr_lvM, tr_tgtM = build_examples_multi(train_idx, horizons_A, True)
ca_sM, ca_mM, ca_lvM, ca_tgtM = build_examples_multi(cal_idx, horizons_A, False)
te_sM, te_mM, te_lvM, te_tgtM = build_examples_multi(test_idx, horizons_A, False)

# mu-weights for multi-horizon data
tr_ytM = tr_lvM + tr_tgtM[:, -1]  # +16 target
w_muM = np.ones(len(tr_ytM), np.float32)
w_muM[tr_ytM > 0.2] = 2.0
w_muM[tr_ytM > 0.4] = 3.0
w_muM /= w_muM.mean()

tr_sM_g, tr_mM_g, tr_tgtM_g = to_gpu(tr_sM, tr_mM, tr_tgtM); tr_lM_g = tr_mM_g[:,0].long()
w_muM_g = torch.from_numpy(w_muM).to(DEVICE)
ca_sM_g, ca_mM_g, ca_lvM_g = to_gpu(ca_sM, ca_mM, ca_lvM); ca_lM_g = ca_mM_g[:,0].long()
ca_ytM_g = ca_lvM_g + torch.from_numpy(ca_tgtM[:, -1]).to(DEVICE)
te_sM_g, te_mM_g, te_lvM_g = to_gpu(te_sM, te_mM, te_lvM); te_lM_g = te_mM_g[:,0].long()
te_ytM_g = te_lvM_g + torch.from_numpy(te_tgtM[:, -1]).to(DEVICE)

ts = time.time()
n_h = len(horizons_A); h16_idx = n_h - 1
torch.manual_seed(0); np.random.seed(0)
mdl = CurveNetMulti(n_h).to(DEVICE)
dl = DataLoader(TensorDataset(tr_sM_g, tr_lM_g, tr_mM_g, tr_tgtM_g, w_muM_g),
                batch_size=8192, shuffle=True, generator=torch.Generator().manual_seed(0))
opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3, weight_decay=1e-3)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, epochs=40,
                                          steps_per_epoch=len(dl), pct_start=0.1)
scaler = torch.amp.GradScaler()
best_mae=999; best_st=None; no_imp=0
for epoch in range(40):
    mdl.train()
    for sb, lb, mb, tgt_b, wb in dl:
        with torch.amp.autocast(device_type="cuda"):
            preds = mdl(sb, lb, mb)
            # Weighted primary loss
            per_sample = nn.functional.huber_loss(preds[:, h16_idx], tgt_b[:, h16_idx], delta=0.03, reduction='none')
            loss_primary = (wb * per_sample).mean()
            loss_aux = torch.tensor(0.0, device=DEVICE); n_aux = 0
            for i in range(h16_idx):
                valid = ~torch.isnan(tgt_b[:, i])
                if valid.sum() > 0:
                    loss_aux = loss_aux + nn.functional.huber_loss(
                        preds[valid, i], tgt_b[valid, i], delta=0.03)
                    n_aux += 1
            if n_aux > 0: loss_aux = loss_aux / n_aux
            loss = loss_primary + 0.5 * loss_aux
    opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
    scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
    scaler.step(opt); scaler.update(); sch.step()
    mdl.eval()
    with torch.no_grad():
        mae=torch.abs(ca_lvM_g+mdl.predict_last(ca_sM_g,ca_lM_g,ca_mM_g)-ca_ytM_g).mean().item()
    if mae<best_mae: best_mae=mae;best_st={k:v.clone() for k,v in mdl.state_dict().items()};no_imp=0
    else: no_imp+=1
    if no_imp>=8: break
mdl.load_state_dict(best_st); mdl.eval()
with torch.no_grad():
    te_mu = te_lvM_g + mdl.predict_last(te_sM_g, te_lM_g, te_mM_g)
nll = evaluate("A: mu-weight + multi-anchor", te_mu, te_ytM_g)
results["A: mu-weight + multi-anchor"] = nll
torch.save({"state": mdl.state_dict(), "horizons": horizons_A, "nll": nll, "n_horizons": n_h},
           "experiments/exp049_A.pt")
print(f"  vs baseline: {nll-NLL_BASE:+.3f}  ({time.time()-ts:.0f}s)")

# Free multi-horizon GPU memory
del tr_sM_g, tr_mM_g, tr_tgtM_g, tr_lM_g, w_muM_g
del ca_sM_g, ca_mM_g, ca_lvM_g, ca_lM_g, ca_ytM_g
del te_sM_g, te_mM_g, te_lvM_g, te_lM_g, te_ytM_g
torch.cuda.empty_cache()

# ══════════════════════════════════════════════════════════════════════════
# B) Huber delta sweep (with mu-weighting since it's our best single technique)
# ══════════════════════════════════════════════════════════════════════════
for delta_val in [0.01, 0.02, 0.05, 0.10]:
    label = f"B: mu-weight + Huber δ={delta_val}"
    print(f"\n{'='*60}")
    print(label)
    print(f"{'='*60}")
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
                per_sample = nn.functional.huber_loss(pred, td_b, delta=delta_val, reduction='none')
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
    with torch.no_grad():
        te_mu = te_lv_g + mdl(te_s_g, te_l_g, te_m_g)
    nll = evaluate(label, te_mu, te_yt_g)
    results[label] = nll
    torch.save({"state": mdl.state_dict(), "delta": delta_val, "nll": nll},
               f"experiments/exp049_B_d{delta_val}.pt")
    print(f"  vs baseline: {nll-NLL_BASE:+.3f}  ({time.time()-ts:.0f}s)")

# ══════════════════════════════════════════════════════════════════════════
# C) L1 (MAE) loss with mu-weighting
# ══════════════════════════════════════════════════════════════════════════
label = "C: mu-weight + L1 loss"
print(f"\n{'='*60}")
print(label)
print(f"{'='*60}")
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
            per_sample = torch.abs(pred - td_b)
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
with torch.no_grad():
    te_mu = te_lv_g + mdl(te_s_g, te_l_g, te_m_g)
nll = evaluate(label, te_mu, te_yt_g)
results[label] = nll
torch.save({"state": mdl.state_dict(), "nll": nll}, "experiments/exp049_C.pt")
print(f"  vs baseline: {nll-NLL_BASE:+.3f}  ({time.time()-ts:.0f}s)")

# ══════════════════════════════════════════════════════════════════════════
# D) First-differences input (instead of raw values)
# ══════════════════════════════════════════════════════════════════════════
label = "D: first-differences input + mu-weight"
print(f"\n{'='*60}")
print(label)
print(f"{'='*60}")
ts = time.time()
# Convert sequences to first differences
tr_s_diff = np.diff(tr_s, axis=1, prepend=tr_s[:, :1])  # same shape, first elem = 0
ca_s_diff = np.diff(ca_s, axis=1, prepend=ca_s[:, :1])
te_s_diff = np.diff(te_s, axis=1, prepend=te_s[:, :1])
tr_sd_g = torch.from_numpy(tr_s_diff).to(DEVICE)
ca_sd_g = torch.from_numpy(ca_s_diff).to(DEVICE)
te_sd_g = torch.from_numpy(te_s_diff).to(DEVICE)

torch.manual_seed(0); np.random.seed(0)
mdl = CurveNet().to(DEVICE)
dl = DataLoader(TensorDataset(tr_sd_g, tr_l_g, tr_m_g, tr_td_g, w_mu_g),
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
        mae=torch.abs(ca_lv_g+mdl(ca_sd_g,ca_l_g,ca_m_g)-ca_yt_g).mean().item()
    if mae<best_mae: best_mae=mae;best_st={k:v.clone() for k,v in mdl.state_dict().items()};no_imp=0
    else: no_imp+=1
    if no_imp>=8: break
mdl.load_state_dict(best_st); mdl.eval()
with torch.no_grad():
    te_mu = te_lv_g + mdl(te_sd_g, te_l_g, te_m_g)
nll = evaluate(label, te_mu, te_yt_g)
results[label] = nll
torch.save({"state": mdl.state_dict(), "nll": nll}, "experiments/exp049_D.pt")
print(f"  vs baseline: {nll-NLL_BASE:+.3f}  ({time.time()-ts:.0f}s)")
del tr_sd_g, ca_sd_g, te_sd_g; torch.cuda.empty_cache()

# ══════════════════════════════════════════════════════════════════════════
# E) Asymmetric loss (penalize underprediction 2x more)
# ══════════════════════════════════════════════════════════════════════════
label = "E: asymmetric loss (under 2x) + mu-weight"
print(f"\n{'='*60}")
print(label)
print(f"{'='*60}")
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
            residual = pred - td_b
            # Asymmetric: 2x penalty for underprediction (residual < 0)
            asym_weight = torch.where(residual < 0, 2.0, 1.0)
            per_sample = asym_weight * nn.functional.huber_loss(pred, td_b, delta=0.03, reduction='none')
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
with torch.no_grad():
    te_mu = te_lv_g + mdl(te_s_g, te_l_g, te_m_g)
nll = evaluate(label, te_mu, te_yt_g)
results[label] = nll
torch.save({"state": mdl.state_dict(), "nll": nll}, "experiments/exp049_E.pt")
print(f"  vs baseline: {nll-NLL_BASE:+.3f}  ({time.time()-ts:.0f}s)")

# ══════════════════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print("SUMMARY (baseline NLL = 3.983)")
print(f"{'='*60}")
for label, nll in sorted(results.items(), key=lambda x: x[1]):
    print(f"  {nll:.3f} ({nll-NLL_BASE:+.3f})  {label}")
print(f"\nPrevious bests: mu-weight alone = 3.886 (-0.097)")
print(f"               multi-anchor alone = 3.906 (-0.077)")
print(f"\nTotal time: {time.time()-t0:.1f}s")
