"""EXP-046: Beta-NLL loss (Stirn et al. 2023).

Reweights NLL gradients by sigma^(2*beta) to prevent sigma inflation.
beta=0: standard NLL (sigma inflates — we saw this in exp043)
beta=0.5: balanced — protects mean predictions
beta=1: fully protects mean (equivalent to Huber on mean + separate sigma)
"""
import sys, time
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from src.data import load_train, get_observed, ANCHORS, N_BINS
from src.fast_knn import truncnorm_pmf_batch, compute_nll, DEVICE

t0 = time.time()
SEQ_LEN = 50; ANCHORS_f = ANCHORS.astype(np.float32); BIN_WIDTH = 1.0 / N_BINS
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

tr_yt = tr_lv + tr_td; ca_yt = ca_lv + ca_td; te_yt = te_lv + te_td
def to_gpu(*a): return [torch.from_numpy(x).to(DEVICE) for x in a]
tr_s_g, tr_m_g, tr_lv_g, tr_yt_g = to_gpu(tr_s, tr_m, tr_lv, tr_yt)
tr_l_g = tr_m_g[:,0].long(); tr_td_g = torch.from_numpy(tr_td).to(DEVICE)
ca_s_g, ca_m_g, ca_lv_g, ca_yt_g = to_gpu(ca_s, ca_m, ca_lv, ca_yt); ca_l_g = ca_m_g[:,0].long()
te_s_g, te_m_g, te_lv_g, te_yt_g = to_gpu(te_s, te_m, te_lv, te_yt); te_l_g = te_m_g[:,0].long()

_normal = torch.distributions.Normal(0, 1)

def beta_nll_loss(mu, log_sigma, y_true, beta=0.5):
    """Beta-NLL: reweight NLL by sigma^(2*beta) to protect mean."""
    sigma = torch.exp(log_sigma).clamp(min=1e-4)
    bin_idx = (y_true * N_BINS).long().clamp(0, N_BINS - 1)
    a = bin_idx.float() / N_BINS; b = a + BIN_WIDTH
    cdf_b = _normal.cdf((b - mu) / sigma); cdf_a = _normal.cdf((a - mu) / sigma)
    cdf_1 = _normal.cdf((1.0 - mu) / sigma); cdf_0 = _normal.cdf((0.0 - mu) / sigma)
    Z = (cdf_1 - cdf_0).clamp(min=1e-10)
    pmf = ((cdf_b - cdf_a) / Z).clamp(min=1e-10)
    nll = -torch.log(pmf)
    # Beta reweighting: detach sigma to prevent gradient through reweighting
    weight = (sigma.detach() ** (2 * beta))
    return (weight * nll).mean()

class ResBlock(nn.Module):
    def __init__(self, ch, k=5):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(ch,ch,k,padding=k//2),nn.BatchNorm1d(ch),nn.ReLU(),
                                  nn.Conv1d(ch,ch,k,padding=k//2),nn.BatchNorm1d(ch))
    def forward(self, x): return torch.relu(self.net(x)+x)

class CurveNetHetero(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(12,16)
        self.stem=nn.Sequential(nn.Conv1d(1,64,5,padding=2),nn.BatchNorm1d(64),nn.ReLU())
        self.body=nn.Sequential(ResBlock(64),ResBlock(64),ResBlock(64),ResBlock(64))
        self.pool=nn.AdaptiveAvgPool1d(8)
        self.shared=nn.Sequential(nn.Linear(64*8+16+2,256),nn.ReLU(),nn.Dropout(0.1),
                                   nn.Linear(256,128),nn.ReLU(),nn.Dropout(0.05))
        self.delta_head=nn.Linear(128,1)
        self.logsig_head=nn.Linear(128,1)
        nn.init.constant_(self.logsig_head.bias, -4.5)
        nn.init.zeros_(self.logsig_head.weight)
    def forward(self, seq, lid, meta):
        x=self.stem(seq.unsqueeze(1));x=self.body(x);x=self.pool(x).flatten(1)
        feat=self.shared(torch.cat([x,self.emb(lid),meta[:,1:]],1))
        return self.delta_head(feat).squeeze(1), self.logsig_head(feat).squeeze(1)

def train_beta_nll(seed, beta):
    torch.manual_seed(seed); np.random.seed(seed)
    mdl = CurveNetHetero().to(DEVICE)
    dl = DataLoader(TensorDataset(tr_s_g, tr_l_g, tr_m_g, tr_lv_g, tr_yt_g),
                    batch_size=8192, shuffle=True, generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, epochs=40,
                                              steps_per_epoch=len(dl), pct_start=0.1)
    scaler = torch.amp.GradScaler()
    best_nll = 999; best_st = None; no_imp = 0
    for epoch in range(40):
        mdl.train()
        for sb, lb, mb, lv_b, yt_b in dl:
            with torch.amp.autocast(device_type="cuda"):
                delta, logsig = mdl(sb, lb, mb)
                mu = lv_b + delta
                loss = beta_nll_loss(mu, logsig, yt_b, beta=beta)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step()
        mdl.eval()
        with torch.no_grad():
            d, ls = mdl(ca_s_g, ca_l_g, ca_m_g)
            mu_ca = ca_lv_g + d; sig_ca = torch.exp(ls)
            pmfs = truncnorm_pmf_batch(mu_ca, sig_ca)
            nll, _, _ = compute_nll(pmfs, ca_yt_g)
        if nll < best_nll:
            best_nll = nll; best_st = {k:v.clone() for k,v in mdl.state_dict().items()}; no_imp=0
        else: no_imp += 1
        if no_imp >= 8: break
    mdl.load_state_dict(best_st)
    return mdl, best_nll

def evaluate(name, mu, sigma, yt):
    pmfs = truncnorm_pmf_batch(mu, sigma)
    nll, mean_nll, _ = compute_nll(pmfs, yt)
    mae = torch.abs(mu - yt).mean().item()
    print(f"  {name:35s}  MAE={mae:.4f}  σ_mean={sigma.mean():.4f}  median_NLL={nll:.3f}  mean_NLL={mean_nll:.3f}")
    return nll

# Known baseline: single model seed=0, Huber loss, global sigma → NLL=3.983
nll_base = 3.983
best_s = 0.013
print(f"\nBaseline reference: median_NLL={nll_base:.3f} (from exp045/047)")

print("\n=== Beta-NLL sweep ===")
for beta in [0.25, 0.5, 0.75, 1.0]:
    ts = time.time()
    mdl, cal_nll = train_beta_nll(seed=0, beta=beta)
    mdl.eval()
    with torch.no_grad():
        d, ls = mdl(te_s_g, te_l_g, te_m_g)
        te_mu = te_lv_g + d; te_sig = torch.exp(ls)
    nll = evaluate(f"Beta-NLL (β={beta})", te_mu, te_sig, te_yt_g)
    # Also try with global sigma
    nll_glob = evaluate(f"Beta-NLL (β={beta}) + global σ", te_mu, torch.full_like(te_mu, best_s), te_yt_g)
    print(f"  vs baseline: learned_σ {nll-nll_base:+.3f}, global_σ {nll_glob-nll_base:+.3f}  ({time.time()-ts:.0f}s)")
    # Save model
    torch.save({"state": mdl.state_dict(), "beta": beta, "nll": nll, "nll_glob": nll_glob},
               f"experiments/exp046_beta{beta}.pt")
    print(f"  Saved experiments/exp046_beta{beta}.pt\n")

print(f"\nTotal time: {time.time()-t0:.1f}s")
