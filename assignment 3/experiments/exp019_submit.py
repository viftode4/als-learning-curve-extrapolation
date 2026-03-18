"""Generate EXP-019 submission from saved ensemble checkpoint."""
import sys, math
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from src.data import load_eval, get_observed, ANCHORS
from src.fast_knn import truncnorm_pmf_batch, DEVICE
from src.submit import make_submission

SEQ_LEN   = 50
META_DIM  = 7
ANCHORS_f = ANCHORS.astype(np.float32)


class ResBlock(nn.Module):
    def __init__(self, ch, k=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch),
        )
    def forward(self, x): return torch.relu(self.net(x) + x)


class CurveNet019(nn.Module):
    SIGMA_SAFE = 0.025

    def __init__(self, n_learners=12, emb_dim=16, ch=96):
        super().__init__()
        self.emb  = nn.Embedding(n_learners, emb_dim)
        self.stem = nn.Sequential(nn.Conv1d(3, ch, 5, padding=2), nn.BatchNorm1d(ch), nn.ReLU())
        self.body = nn.Sequential(*[ResBlock(ch) for _ in range(6)])
        self.pool = nn.AdaptiveAvgPool1d(8)
        head_in   = ch * 8 + emb_dim + (META_DIM - 1)
        self.loc_head = nn.Sequential(
            nn.Linear(head_in, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.05),
            nn.Linear(128, 1),
        )
        self.sig_head = nn.Sequential(
            nn.Linear(head_in, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )
        self.sig_head[-1].bias.data.fill_(math.log(0.015))

    def forward(self, seq, lid, meta):
        x = self.stem(seq); x = self.body(x); x = self.pool(x).flatten(1)
        feat = torch.cat([x, self.emb(lid), meta[:, 1:]], 1)
        loc  = self.loc_head(feat).squeeze(1)
        sig_learned = torch.clamp(torch.exp(self.sig_head(feat).squeeze(1)), 0.003, 0.15)
        sig = 0.85 * sig_learned + 0.15 * self.SIGMA_SAFE
        return loc, sig


# Load checkpoint
ckpt = torch.load("experiments/exp019_model.pt", map_location=DEVICE)
models = []
for state in ckpt["states"]:
    m = CurveNet019().to(DEVICE)
    m.load_state_dict(state)
    m.eval()
    models.append(m)
sigma_global = ckpt["sigma"]
use_learned  = ckpt["use_learned_sigma"]
print(f"Loaded {len(models)} models | global_σ={sigma_global:.3f} | use_learned={use_learned}")

# Build eval features
eval_data, eval_learner = load_eval()
print(f"Eval curves: {len(eval_data)}")

seqs, metas, last_vals = [], [], []
for i, curve in enumerate(eval_data):
    obs_idx, obs_vals = get_observed(curve)
    lid  = int(eval_learner[i])
    vals = obs_vals.astype(np.float32)
    n    = len(vals)
    raw  = vals[-SEQ_LEN:] if n >= SEQ_LEN else np.concatenate([np.full(SEQ_LEN-n, vals[0], np.float32), vals])

    # 3 channels
    diff_ch  = np.concatenate([[0.0], np.diff(raw)]).astype(np.float32)
    first_v  = max(float(raw[0]), 0.001)
    log_rel  = np.log(np.maximum(raw, 0.001) / first_v).astype(np.float32)
    seq_3ch  = np.stack([raw, diff_ch, log_rel], axis=0)  # (3, SEQ_LEN)

    # Rich meta
    last_val = float(raw[-1])
    k = min(5, len(raw) - 1)
    if k >= 2:
        lx = np.arange(k, dtype=np.float32)
        ly = np.log(np.maximum(raw[-k:], 0.001))
        mx, my = lx.mean(), ly.mean()
        slope = float(np.clip(np.sum((lx-mx)*(ly-my)) / (np.sum((lx-mx)**2) + 1e-8), -3.0, 0.0))
    else:
        slope = -0.3
    spread   = float(np.std(raw[-min(10, len(raw)):])) if len(raw) > 1 else 0.01
    first_all = max(float(vals[0]), 0.001)
    rel_prog = float(min((first_all - last_val) / first_all, 1.0))

    seqs.append(seq_3ch)
    metas.append([lid, min(n, SEQ_LEN)/SEQ_LEN, float(ANCHORS_f[obs_idx[-1]])/10000.0,
                  last_val, (slope+3.0)/3.0, min(spread*50, 1.0), rel_prog])
    last_vals.append(last_val)

seqs_t = torch.from_numpy(np.stack(seqs).astype(np.float32)).to(DEVICE)
meta_t = torch.from_numpy(np.array(metas, np.float32)).to(DEVICE)
lid_t  = meta_t[:, 0].long()
lv_t   = torch.tensor(last_vals, dtype=torch.float32, device=DEVICE)

# Ensemble predictions
with torch.no_grad():
    all_locs = []; all_sigs = []
    for m in models:
        loc, sig = m(seqs_t, lid_t, meta_t)
        all_locs.append(loc); all_sigs.append(sig)
    ens_locs = torch.stack(all_locs).mean(0)
    ens_sigs = torch.stack(all_sigs).mean(0)

y_preds = lv_t + ens_locs
print(f"y_pred: min={y_preds.min():.4f} max={y_preds.max():.4f} mean={y_preds.mean():.4f}")
print(f"σ_pred: min={ens_sigs.min():.4f} median={ens_sigs.median():.4f} max={ens_sigs.max():.4f}")

# Build PMFs
if use_learned:
    sigma_t = ens_sigs
    out_path = f"submissions/exp019_learned_sigma.csv"
else:
    sigma_t  = torch.full_like(y_preds, sigma_global)
    out_path = f"submissions/exp019_global_s{int(sigma_global*1000):03d}.csv"

pmfs = truncnorm_pmf_batch(y_preds, sigma_t).cpu()
make_submission(pmfs, out_path)
print(f"Saved: {out_path}")

# Also save the other version for comparison
if use_learned:
    out_path2 = f"submissions/exp019_global_s{int(sigma_global*1000):03d}.csv"
    pmfs2 = truncnorm_pmf_batch(y_preds, torch.full_like(y_preds, sigma_global)).cpu()
    make_submission(pmfs2, out_path2)
    print(f"Also saved: {out_path2}")
