"""Generate exp016 ensemble submission."""
import sys, math
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from src.data import load_eval, get_observed, ANCHORS
from src.fast_knn import truncnorm_pmf_batch, DEVICE
from src.submit import make_submission

SEQ_LEN = 50
ANCHORS_f = ANCHORS.astype(np.float32)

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

# Load ensemble
ckpt = torch.load("experiments/exp016_ensemble.pt", map_location=DEVICE)
sigma = ckpt["sigma"]
models = []
for state in ckpt["states"]:
    m = CurveNet().to(DEVICE)
    m.load_state_dict(state)
    m.eval()
    models.append(m)
print(f"Loaded {len(models)} models, sigma={sigma:.3f}")

# Build eval inputs
eval_data, eval_learner = load_eval()
print(f"Eval curves: {len(eval_data)}")

seqs, metas, last_vals = [], [], []
for i, curve in enumerate(eval_data):
    obs_idx, obs_vals = get_observed(curve)
    lid = int(eval_learner[i])
    vals = obs_vals.astype(np.float32)
    n = len(vals)
    raw = vals[-SEQ_LEN:] if n >= SEQ_LEN else np.concatenate([np.full(SEQ_LEN-n, vals[0], np.float32), vals])
    seqs.append(raw)
    metas.append([lid, min(n,50)/50.0, float(ANCHORS_f[obs_idx[-1]])/10000.0])
    last_vals.append(float(raw[-1]))

seqs_t  = torch.from_numpy(np.stack(seqs)).to(DEVICE)
meta_t  = torch.from_numpy(np.array(metas, np.float32)).to(DEVICE)
lid_t   = meta_t[:,0].long()
lv_t    = torch.tensor(last_vals, dtype=torch.float32, device=DEVICE)

# Ensemble delta predictions → y_pred
with torch.no_grad():
    delta_preds = torch.stack([m(seqs_t, lid_t, meta_t) for m in models]).mean(0)
y_preds = lv_t + delta_preds

print(f"y_pred: min={y_preds.min():.4f} max={y_preds.max():.4f} mean={y_preds.mean():.4f}")

pmfs = truncnorm_pmf_batch(y_preds, torch.full_like(y_preds, sigma)).cpu()
out = "submissions/exp016_delta_ens3_s011.csv"
make_submission(pmfs, out)
print(f"Saved: {out}")
