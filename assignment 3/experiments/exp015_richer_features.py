"""EXP-015: Richer meta-features + ensemble strategy.

Key insight: the model doesn't explicitly see last_val or local slope.
The CNN has to infer these from the sequence. Adding them directly should help.

New meta features (beyond lid, n_obs, last_anchor):
  - last_val:      last observed error rate (most predictive single feature)
  - recent_slope:  slope of last 5 points in log(error) vs log(n) space
  - spread:        std of last 10 points (local noise estimate)
  - rel_progress:  (first_val - last_val) / first_val  (how much improved)

Also: train 5 models with different seeds, ensemble predictions.
"""
import sys, time, math
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from src.data import load_train, load_eval, get_observed, ANCHORS
from src.fast_knn import truncnorm_pmf_batch, compute_nll, DEVICE
from src.submit import make_submission

t0 = time.time()
SEQ_LEN   = 50
ANCHORS_f = ANCHORS.astype(np.float32)
data, learner = load_train()

# Same 3-way split as exp011 for fair comparison
rng = np.random.default_rng(42)
train_idx, cal_idx, test_idx = [], [], []
for lid in range(12):
    mask = np.where(learner == lid)[0]
    perm = rng.permutation(mask)
    n = len(perm); nt = int(n * 0.15)
    test_idx.extend(perm[:nt]); cal_idx.extend(perm[nt:2*nt]); train_idx.extend(perm[2*nt:])
train_idx, cal_idx, test_idx = map(np.array, [train_idx, cal_idx, test_idx])
print(f"Split: train={len(train_idx)} cal={len(cal_idx)} test={len(test_idx)}")


def extract_features(vals, n_obs):
    """Extract richer features from observed curve."""
    n = len(vals)
    last_val = float(vals[-1])
    first_val = float(vals[0]) if n > 0 else last_val

    # Log-log slope over last min(5,n-1) points
    k = min(5, n-1)
    if k >= 2:
        lx = np.log(np.maximum(ANCHORS_f[:k], 1.0))  # placeholder, use indices
        ly = np.log(np.maximum(vals[-k:], 0.001))
        # simple linear regression slope
        lx_use = np.arange(k, dtype=np.float32)
        mx, my = lx_use.mean(), ly.mean()
        slope = float(np.sum((lx_use - mx) * (ly - my)) / (np.sum((lx_use - mx)**2) + 1e-8))
        slope = np.clip(slope, -3.0, 0.0)
    else:
        slope = -0.3  # default

    spread = float(np.std(vals[-min(10,n):])) if n > 1 else 0.01
    rel_prog = float((first_val - last_val) / max(first_val, 0.001))
    return last_val, slope, spread, rel_prog


def build_examples(curve_indices, multi_truncate=True):
    seqs, metas, targets = [], [], []
    for ci in curve_indices:
        curve = data[ci]; valid = np.where(~np.isnan(curve))[0]
        if len(valid) < 17: continue
        lid = int(learner[ci]); vals = curve[valid].astype(np.float32)
        eps = range(max(10, len(valid)-50), len(valid)-16+1) if multi_truncate else [len(valid)-16]
        for ep in eps:
            kept = valid[:ep]; ti = kept[-1]+16
            if ti >= 137 or np.isnan(curve[ti]): continue
            n = ep; raw = vals[max(0,n-SEQ_LEN):n]
            if len(raw) < SEQ_LEN:
                raw = np.concatenate([np.full(SEQ_LEN-len(raw), raw[0], np.float32), raw])
            last_val, slope, spread, rel_prog = extract_features(raw, n)
            meta = [
                lid,
                min(n,50)/50.0,                              # n_obs
                float(ANCHORS_f[kept[-1]])/10000.0,          # last_anchor
                last_val,                                     # last observed value ← KEY
                (slope + 3.0) / 3.0,                         # slope normalized to [0,1]
                min(spread * 50, 1.0),                       # spread
                min(rel_prog, 1.0),                          # relative progress
            ]
            seqs.append(raw); metas.append(meta); targets.append(float(curve[ti]))
    seqs_a = np.stack(seqs).astype(np.float32)
    meta_a = np.array(metas, dtype=np.float32)
    tgts_a = np.array(targets, dtype=np.float32)
    return seqs_a, meta_a, tgts_a

META_DIM = 7  # lid + 6 features

print("Building datasets...")
tb = time.time()
tr_s, tr_m, tr_t = build_examples(train_idx, multi_truncate=True)
ca_s, ca_m, ca_t = build_examples(cal_idx,   multi_truncate=False)
te_s, te_m, te_t = build_examples(test_idx,  multi_truncate=False)
print(f"  Train={len(tr_t)}, Cal={len(ca_t)}, Test={len(te_t)}  ({time.time()-tb:.1f}s)")

def to_gpu(*arrs): return [torch.from_numpy(a).to(DEVICE) for a in arrs]
tr_s_g, tr_m_g, tr_t_g = to_gpu(tr_s, tr_m, tr_t); tr_l_g = tr_m_g[:,0].long()
ca_s_g, ca_m_g, ca_t_g = to_gpu(ca_s, ca_m, ca_t); ca_l_g = ca_m_g[:,0].long()
te_s_g, te_m_g, te_t_g = to_gpu(te_s, te_m, te_t); te_l_g = te_m_g[:,0].long()


# ── Model ────────────────────────────────────────────────────────────────────
class ResBlock(nn.Module):
    def __init__(self, ch, k=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch),
        )
    def forward(self, x): return torch.relu(self.net(x) + x)


class CurveNetRich(nn.Module):
    def __init__(self, n_learners=12, emb_dim=16, ch=64, meta_dim=META_DIM):
        super().__init__()
        self.emb  = nn.Embedding(n_learners, emb_dim)
        self.stem = nn.Sequential(nn.Conv1d(1, ch, 5, padding=2), nn.BatchNorm1d(ch), nn.ReLU())
        self.body = nn.Sequential(ResBlock(ch), ResBlock(ch), ResBlock(ch), ResBlock(ch))
        self.pool = nn.AdaptiveAvgPool1d(8)
        scalar_in  = meta_dim - 1   # all except lid
        head_in    = ch*8 + emb_dim + scalar_in
        self.head  = nn.Sequential(
            nn.Linear(head_in, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.05),
            nn.Linear(128, 1),
        )
    def forward(self, seq, lid, meta):
        x = self.stem(seq.unsqueeze(1)); x = self.body(x); x = self.pool(x).flatten(1)
        return self.head(torch.cat([x, self.emb(lid), meta[:,1:]], 1)).squeeze(1)


def train_one_model(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    mdl = CurveNetRich().to(DEVICE)
    dl  = DataLoader(TensorDataset(tr_s_g, tr_l_g, tr_m_g, tr_t_g),
                     batch_size=4096, shuffle=True, drop_last=False,
                     generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, epochs=60,
                                              steps_per_epoch=len(dl), pct_start=0.1)
    best_cal = 999; best_st = None; no_imp = 0

    for epoch in range(60):
        mdl.train()
        for sb, lb, mb, tb_ in dl:
            pred = mdl(sb, lb, mb)
            loss = nn.functional.huber_loss(pred, tb_, delta=0.05)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step(); sch.step()

        mdl.eval()
        with torch.no_grad():
            cp = mdl(ca_s_g, ca_l_g, ca_m_g)
            cm = torch.abs(cp - ca_t_g).mean().item()
        if cm < best_cal:
            best_cal = cm; best_st = {k: v.clone() for k, v in mdl.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
        if no_imp >= 12:
            break

    mdl.load_state_dict(best_st)
    return mdl, best_cal


# ── Train ensemble of N_ENSEMBLE models ─────────────────────────────────────
N_ENSEMBLE = 5
print(f"\n--- Training {N_ENSEMBLE} models ---")
models = []
for i in range(N_ENSEMBLE):
    print(f"\nModel {i+1}/{N_ENSEMBLE} (seed={i})...")
    mdl, best_cal = train_one_model(seed=i)
    mdl.eval()
    models.append(mdl)
    with torch.no_grad():
        tp = mdl(te_s_g, te_l_g, te_m_g)
        tm = torch.abs(tp - te_t_g).mean().item()
    print(f"  cal_MAE={best_cal:.4f}  test_MAE={tm:.4f}")

# ── Ensemble predictions ─────────────────────────────────────────────────────
print("\n--- Evaluating ensemble ---")
with torch.no_grad():
    ca_preds = [m(ca_s_g, ca_l_g, ca_m_g) for m in models]
    te_preds = [m(te_s_g, te_l_g, te_m_g) for m in models]

ca_ens = torch.stack(ca_preds).mean(0)
te_ens = torch.stack(te_preds).mean(0)
print(f"Cal MAE (ens): {torch.abs(ca_ens - ca_t_g).mean():.4f}")
print(f"Test MAE (ens): {torch.abs(te_ens - te_t_g).mean():.4f}")

# ── Sigma calibration on cal ─────────────────────────────────────────────────
print("\n--- Global sigma calibration (ensemble) ---")
best_sigma = 0.013; best_nll = 999
for s in [x/1000 for x in range(5, 40)]:
    pmfs = truncnorm_pmf_batch(ca_ens, torch.full_like(ca_ens, s))
    nll, _, _ = compute_nll(pmfs, ca_t_g)
    if nll < best_nll: best_nll = nll; best_sigma = s
print(f"  Best sigma={best_sigma:.3f}  cal_NLL={best_nll:.3f}")

pmfs = truncnorm_pmf_batch(te_ens, torch.full_like(te_ens, best_sigma))
te_nll, te_mean, _ = compute_nll(pmfs, te_t_g)
print(f"  Test NLL={te_nll:.3f} (mean={te_mean:.3f})  gap={te_nll-best_nll:+.3f}")

# Also single-model comparison
with torch.no_grad():
    te_single = models[0](te_s_g, te_l_g, te_m_g)
best_s_single = 0.013; best_n_single = 999
for s in [x/1000 for x in range(5, 40)]:
    pmfs_s = truncnorm_pmf_batch(te_single, torch.full_like(te_single, s))
    nll_s, _, _ = compute_nll(pmfs_s, te_t_g)
    if nll_s < best_n_single: best_n_single = nll_s; best_s_single = s
print(f"\nSingle model (seed=0):  test_NLL={best_n_single:.3f} sigma={best_s_single:.3f}")
print(f"Ensemble ({N_ENSEMBLE} models): test_NLL={te_nll:.3f}")
print(f"Baseline exp011:      4.005")

# Save ensemble
torch.save({
    "states": [m.state_dict() for m in models],
    "sigma":  best_sigma,
    "meta_dim": META_DIM,
    "seq_len": SEQ_LEN,
}, "experiments/exp015_ensemble.pt")
print(f"\nDone in {time.time()-t0:.1f}s")
