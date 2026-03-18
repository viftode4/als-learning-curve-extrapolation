"""
EXP-024: Anchor-conditional sigma calibration on EXP-016 predictions.

Key idea: sigma should NOT be global. A curve at anchor 5 (still steeply falling)
has very different uncertainty than one at anchor 120 (nearly flat).

Method:
- Load EXP-016 ensemble (best Kaggle model, no retraining needed)
- Run on cal set → group residuals by last_observed_anchor bucket
- Find best sigma per bucket via grid search
- Apply at inference: look up sigma from bucket table

Lecture connection: post-hoc calibration — keep the model fixed, only tune the
uncertainty estimate. Separates learning from calibration.
"""
import sys
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from src.data import load_train, load_eval, get_observed, ANCHORS, N_BINS
from src.fast_knn import truncnorm_pmf_batch, compute_nll, DEVICE
from src.submit import make_submission

SEQ_LEN   = 50
ANCHORS_f = ANCHORS.astype(np.float32)
N_BUCKETS = 8  # anchor position buckets

# ── Load EXP-016 model ────────────────────────────────────────────────────────
class ResBlock(nn.Module):
    def __init__(self, ch, k=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch),
        )
    def forward(self, x): return torch.relu(self.net(x) + x)

class CurveNet(nn.Module):
    def __init__(self, n_learners=12, emb_dim=16, ch=64):
        super().__init__()
        self.emb  = nn.Embedding(n_learners, emb_dim)
        self.stem = nn.Sequential(nn.Conv1d(1, ch, 5, padding=2), nn.BatchNorm1d(ch), nn.ReLU())
        self.body = nn.Sequential(ResBlock(ch), ResBlock(ch), ResBlock(ch), ResBlock(ch))
        self.pool = nn.AdaptiveAvgPool1d(8)
        head_in = ch*8 + emb_dim + 2
        self.head = nn.Sequential(
            nn.Linear(head_in, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.05),
            nn.Linear(128, 1),
        )
    def forward(self, seq, lid, meta):
        x = self.stem(seq.unsqueeze(1)); x = self.body(x); x = self.pool(x).flatten(1)
        return self.head(torch.cat([x, self.emb(lid), meta[:,1:]], 1)).squeeze(1)

ckpt = torch.load("experiments/exp016_ensemble.pt", map_location=DEVICE)
models = []
for state in ckpt["states"]:
    m = CurveNet().to(DEVICE); m.load_state_dict(state); m.eval()
    models.append(m)
global_sigma = ckpt["sigma"]
print(f"Loaded {len(models)} EXP-016 models, global σ={global_sigma:.3f}")

# ── Build cal set ─────────────────────────────────────────────────────────────
data, learner = load_train()
rng = np.random.default_rng(42)
train_idx, cal_idx, test_idx = [], [], []
for lid in range(12):
    mask = np.where(learner == lid)[0]
    perm = rng.permutation(mask)
    n = len(perm); nt = int(n * 0.15)
    test_idx.extend(perm[:nt]); cal_idx.extend(perm[nt:2*nt]); train_idx.extend(perm[2*nt:])
cal_idx = np.array(cal_idx)
print(f"Cal set: {len(cal_idx)} curves")

def build_features(curve_indices, multi_truncate=False):
    seqs, metas, last_vals, targets, last_anchors = [], [], [], [], []
    for ci in curve_indices:
        curve = data[ci]
        valid = np.where(~np.isnan(curve))[0]
        if len(valid) < 17: continue
        lid = int(learner[ci])
        vals = curve[valid].astype(np.float32)

        ep_list = range(max(10, len(valid)-SEQ_LEN), len(valid)-16+1) if multi_truncate else [len(valid)-16]
        for ep in ep_list:
            kept = valid[:ep]; ti = kept[-1] + 16
            if ti >= 137 or np.isnan(curve[ti]): continue
            n = ep
            raw = vals[max(0, n-SEQ_LEN):n]
            if len(raw) < SEQ_LEN:
                raw = np.concatenate([np.full(SEQ_LEN-len(raw), raw[0], np.float32), raw])
            last_val = float(raw[-1])
            seqs.append(raw)
            metas.append([lid, min(n, SEQ_LEN)/SEQ_LEN, float(ANCHORS_f[kept[-1]])/10000.0])
            last_vals.append(last_val)
            targets.append(float(curve[ti]))
            last_anchors.append(int(kept[-1]))  # last observed anchor index
    return seqs, metas, last_vals, targets, last_anchors

print("Building cal features...")
ca_seqs, ca_metas, ca_lv, ca_tgt, ca_anchors = build_features(cal_idx)
ca_s = torch.from_numpy(np.stack(ca_seqs)).to(DEVICE)
ca_m = torch.from_numpy(np.array(ca_metas, np.float32)).to(DEVICE)
ca_l = ca_m[:, 0].long()
ca_lv_t = torch.tensor(ca_lv, dtype=torch.float32, device=DEVICE)
ca_tgt_t = torch.tensor(ca_tgt, dtype=torch.float32, device=DEVICE)
ca_anchors = np.array(ca_anchors)
print(f"Cal examples: {len(ca_lv)}")

with torch.no_grad():
    ca_delta = torch.stack([m(ca_s, ca_l, ca_m) for m in models]).mean(0)
ca_ypred = ca_lv_t + ca_delta

# ── Global sigma baseline ─────────────────────────────────────────────────────
pmfs_global = truncnorm_pmf_batch(ca_ypred, torch.full_like(ca_ypred, global_sigma))
nll_global, _, _ = compute_nll(pmfs_global, ca_tgt_t)
print(f"\nGlobal σ={global_sigma:.3f}  cal NLL={nll_global:.4f}  (baseline)")

# ── Anchor-bucket sigma calibration ──────────────────────────────────────────
# Divide anchor range 0-120 into N_BUCKETS equal buckets
bucket_edges = np.linspace(0, 121, N_BUCKETS + 1).astype(int)
bucket_ids = np.digitize(ca_anchors, bucket_edges[1:])  # 0-indexed bucket

print(f"\nAnchor buckets ({N_BUCKETS} buckets):")
sigma_table = {}
for b in range(N_BUCKETS):
    mask = bucket_ids == b
    if mask.sum() < 10:
        sigma_table[b] = global_sigma
        continue
    yp_b = ca_ypred[mask]
    yt_b = ca_tgt_t[mask]
    anchor_range = f"{bucket_edges[b]}-{bucket_edges[b+1]-1}"

    best_s, best_nll = global_sigma, 999
    for s in [x/1000 for x in range(3, 50)]:
        pmfs = truncnorm_pmf_batch(yp_b, torch.full_like(yp_b, s))
        nll, _, _ = compute_nll(pmfs, yt_b)
        if nll < best_nll:
            best_nll = nll; best_s = s
    sigma_table[b] = best_s
    print(f"  bucket {b} (anchors {anchor_range}): n={mask.sum():4d}  best σ={best_s:.3f}  NLL={best_nll:.4f}")

# ── Evaluate anchor-conditional sigma on cal set ──────────────────────────────
ca_sigmas = torch.tensor([sigma_table[b] for b in bucket_ids], dtype=torch.float32, device=DEVICE)
pmfs_cond = truncnorm_pmf_batch(ca_ypred, ca_sigmas)
nll_cond, _, _ = compute_nll(pmfs_cond, ca_tgt_t)
print(f"\nAnchor-conditional σ:  cal NLL={nll_cond:.4f}  (delta={nll_cond-nll_global:+.4f})")

# Also try 2D: anchor × last_val buckets
print("\n--- 2D: anchor × last_val ---")
lv_buckets = np.array([0 if v > 0.2 else 1 for v in ca_lv])  # high/low error
sigma_table_2d = {}
for b in range(N_BUCKETS):
    for lv_b in range(2):
        mask = (bucket_ids == b) & (lv_buckets == lv_b)
        if mask.sum() < 10:
            sigma_table_2d[(b, lv_b)] = sigma_table[b]
            continue
        yp_b = ca_ypred[mask]; yt_b = ca_tgt_t[mask]
        best_s, best_nll = sigma_table[b], 999
        for s in [x/1000 for x in range(3, 50)]:
            pmfs = truncnorm_pmf_batch(yp_b, torch.full_like(yp_b, s))
            nll, _, _ = compute_nll(pmfs, yt_b)
            if nll < best_nll:
                best_nll = nll; best_s = s
        sigma_table_2d[(b, lv_b)] = best_s

ca_lv_b = np.array([0 if v > 0.2 else 1 for v in ca_lv])
ca_sigmas_2d = torch.tensor(
    [sigma_table_2d[(b, lv_b)] for b, lv_b in zip(bucket_ids, ca_lv_b)],
    dtype=torch.float32, device=DEVICE
)
pmfs_2d = truncnorm_pmf_batch(ca_ypred, ca_sigmas_2d)
nll_2d, _, _ = compute_nll(pmfs_2d, ca_tgt_t)
print(f"2D σ:  cal NLL={nll_2d:.4f}  (delta={nll_2d-nll_global:+.4f})")

# ── Generate eval submission ───────────────────────────────────────────────────
eval_data, eval_learner = load_eval()
print(f"\nBuilding eval submission ({len(eval_data)} curves)...")

eval_seqs, eval_metas, eval_lv, eval_anchors = [], [], [], []
for i, curve in enumerate(eval_data):
    obs_idx, obs_vals = get_observed(curve)
    lid = int(eval_learner[i])
    vals = obs_vals.astype(np.float32)
    n = len(vals)
    raw = vals[-SEQ_LEN:] if n >= SEQ_LEN else np.concatenate(
        [np.full(SEQ_LEN-n, vals[0], np.float32), vals])
    eval_seqs.append(raw)
    eval_metas.append([lid, min(n, SEQ_LEN)/SEQ_LEN, float(ANCHORS_f[obs_idx[-1]])/10000.0])
    eval_lv.append(float(raw[-1]))
    eval_anchors.append(int(obs_idx[-1]))

ev_s = torch.from_numpy(np.stack(eval_seqs)).to(DEVICE)
ev_m = torch.from_numpy(np.array(eval_metas, np.float32)).to(DEVICE)
ev_l = ev_m[:, 0].long()
ev_lv_t = torch.tensor(eval_lv, dtype=torch.float32, device=DEVICE)
ev_anchors = np.array(eval_anchors)

with torch.no_grad():
    ev_delta = torch.stack([m(ev_s, ev_l, ev_m) for m in models]).mean(0)
ev_ypred = ev_lv_t + ev_delta

ev_bucket_ids = np.digitize(ev_anchors, bucket_edges[1:])

# Use whichever sigma approach was better on cal
if nll_2d < nll_cond:
    ev_lv_b = np.array([0 if v > 0.2 else 1 for v in eval_lv])
    ev_sigmas = torch.tensor(
        [sigma_table_2d[(b, lv_b)] for b, lv_b in zip(ev_bucket_ids, ev_lv_b)],
        dtype=torch.float32, device=DEVICE
    )
    tag = "2d"
else:
    ev_sigmas = torch.tensor(
        [sigma_table[b] for b in ev_bucket_ids],
        dtype=torch.float32, device=DEVICE
    )
    tag = "anch"

pmfs_ev = truncnorm_pmf_batch(ev_ypred, ev_sigmas)
out = f"submissions/exp024_{tag}_sigma.csv"
make_submission(pmfs_ev.cpu().numpy(), out)
print(f"\nBest: {tag}  cal NLL improvement: {min(nll_cond,nll_2d)-nll_global:+.4f}")
print(f"EXP-016 global baseline: {nll_global:.4f}")
