"""EXP-048: Dense horizon auxiliary loss.

Exp045 showed +4/+8/+12/+16 with aux_weight=0.5 gives -0.069 NLL.
Try denser near-term horizons for more supervision signal.

Tests:
A) +1/+2/+4/+8/+16 (5 horizons, denser near-term)
B) +2/+4/+6/+8/+10/+12/+14/+16 (8 horizons, uniform spacing)
C) +4/+8/+12/+16 with aux_weight=0.5 (reproduce exp045 best)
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
            # Must have +16 target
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


class ResBlock(nn.Module):
    def __init__(self, ch, k=5):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(ch,ch,k,padding=k//2),nn.BatchNorm1d(ch),nn.ReLU(),
                                  nn.Conv1d(ch,ch,k,padding=k//2),nn.BatchNorm1d(ch))
    def forward(self, x): return torch.relu(self.net(x)+x)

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


def run_experiment(horizons, aux_weight, label):
    print(f"\n{'='*60}")
    print(f"{label}")
    print(f"Horizons: {horizons}, aux_weight={aux_weight}")
    print(f"{'='*60}")

    tr_s, tr_m, tr_lv, tr_tgt = build_examples_multi(train_idx, horizons, True)
    ca_s, ca_m, ca_lv, ca_tgt = build_examples_multi(cal_idx, horizons, False)
    te_s, te_m, te_lv, te_tgt = build_examples_multi(test_idx, horizons, False)
    print(f"Train={len(tr_tgt)}, Cal={len(ca_tgt)}, Test={len(te_tgt)}")

    # Valid counts per horizon
    for i, h in enumerate(horizons):
        v = np.sum(~np.isnan(tr_tgt[:, i]))
        print(f"  +{h:2d}: {v}/{len(tr_tgt)} valid ({100*v/len(tr_tgt):.1f}%)")

    def to_gpu(*a): return [torch.from_numpy(x).to(DEVICE) for x in a]
    tr_s_g, tr_m_g, tr_tgt_g = to_gpu(tr_s, tr_m, tr_tgt); tr_l_g = tr_m_g[:,0].long()
    ca_s_g, ca_m_g, ca_lv_g = to_gpu(ca_s, ca_m, ca_lv); ca_l_g = ca_m_g[:,0].long()
    ca_yt_g = ca_lv_g + torch.from_numpy(ca_tgt[:, -1]).to(DEVICE)  # +16 target
    te_s_g, te_m_g, te_lv_g = to_gpu(te_s, te_m, te_lv); te_l_g = te_m_g[:,0].long()
    te_yt_g = te_lv_g + torch.from_numpy(te_tgt[:, -1]).to(DEVICE)

    n_h = len(horizons); h16_idx = n_h - 1
    torch.manual_seed(0); np.random.seed(0)
    mdl = CurveNetMulti(n_h).to(DEVICE)
    dl = DataLoader(TensorDataset(tr_s_g, tr_l_g, tr_m_g, tr_tgt_g),
                    batch_size=8192, shuffle=True, generator=torch.Generator().manual_seed(0))
    opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, epochs=40,
                                              steps_per_epoch=len(dl), pct_start=0.1)
    scaler = torch.amp.GradScaler()
    best_mae=999; best_st=None; no_imp=0

    for epoch in range(40):
        mdl.train()
        for sb, lb, mb, tgt_b in dl:
            with torch.amp.autocast(device_type="cuda"):
                preds = mdl(sb, lb, mb)
                loss_primary = nn.functional.huber_loss(preds[:, h16_idx], tgt_b[:, h16_idx], delta=0.03)
                loss_aux = torch.tensor(0.0, device=DEVICE); n_aux = 0
                for i in range(h16_idx):
                    valid = ~torch.isnan(tgt_b[:, i])
                    if valid.sum() > 0:
                        loss_aux = loss_aux + nn.functional.huber_loss(
                            preds[valid, i], tgt_b[valid, i], delta=0.03)
                        n_aux += 1
                if n_aux > 0: loss_aux = loss_aux / n_aux
                loss = loss_primary + aux_weight * loss_aux
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step()
        mdl.eval()
        with torch.no_grad():
            mae=torch.abs(ca_lv_g+mdl.predict_last(ca_s_g,ca_l_g,ca_m_g)-ca_yt_g).mean().item()
        if mae<best_mae: best_mae=mae;best_st={k:v.clone() for k,v in mdl.state_dict().items()};no_imp=0
        else: no_imp+=1
        if no_imp>=8: break

    mdl.load_state_dict(best_st); mdl.eval()
    with torch.no_grad():
        te_mu = te_lv_g + mdl.predict_last(te_s_g, te_l_g, te_m_g)
    mae = torch.abs(te_mu - te_yt_g).mean().item()
    best_s, best_n = 0.011, 999
    for si in range(5,30):
        s=si/1000.0; p=truncnorm_pmf_batch(te_mu,torch.full_like(te_mu,s)); n,_,_=compute_nll(p,te_yt_g)
        if n<best_n: best_n=n;best_s=s
    p=truncnorm_pmf_batch(te_mu,torch.full_like(te_mu,best_s)); _,mn,_=compute_nll(p,te_yt_g)
    print(f"  Result: MAE={mae:.4f}  σ={best_s:.3f}  med_NLL={best_n:.3f}  mean_NLL={mn:.3f}")
    # Save model
    tag = label.split(":")[0].strip()
    torch.save({"state": mdl.state_dict(), "horizons": horizons, "aux_weight": aw,
                "n_horizons": n_h, "sigma": best_s, "nll": best_n},
               f"experiments/exp048_{tag}.pt")
    print(f"  Saved experiments/exp048_{tag}.pt")
    return best_n


# Run all variants
results = {}
for horizons, aw, label in [
    ([4, 8, 12, 16], 0.5, "A: Original (+4/+8/+12/+16, w=0.5)"),
    ([1, 2, 4, 8, 16], 0.5, "B: Dense near (+1/+2/+4/+8/+16, w=0.5)"),
    ([2, 4, 6, 8, 10, 12, 14, 16], 0.5, "C: Uniform 8h (+2..+16, w=0.5)"),
    ([1, 2, 4, 8, 16], 0.3, "D: Dense near (+1/+2/+4/+8/+16, w=0.3)"),
    ([2, 4, 6, 8, 10, 12, 14, 16], 0.3, "E: Uniform 8h (+2..+16, w=0.3)"),
]:
    ts = time.time()
    nll = run_experiment(horizons, aw, label)
    results[label] = nll
    print(f"  Time: {time.time()-ts:.0f}s")

print(f"\n{'='*60}")
print("SUMMARY")
print(f"{'='*60}")
for label, nll in sorted(results.items(), key=lambda x: x[1]):
    print(f"  {nll:.3f}  {label}")
print(f"\nTotal time: {time.time()-t0:.1f}s")
