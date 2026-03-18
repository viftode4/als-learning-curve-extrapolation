"""Generate exp011 submission using saved model."""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from src.data import load_eval, get_observed, ANCHORS
from src.fast_knn import truncnorm_pmf_batch, DEVICE
from src.submit import make_submission

SEQ_LEN = 50

class ResBlock(nn.Module):
    def __init__(self, ch, k=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch),
        )
    def forward(self, x):
        return torch.relu(self.net(x) + x)

class CurveNet(nn.Module):
    def __init__(self, n_learners=12, emb_dim=16, ch=64):
        super().__init__()
        self.emb = nn.Embedding(n_learners, emb_dim)
        self.stem = nn.Sequential(
            nn.Conv1d(1, ch, 5, padding=2), nn.BatchNorm1d(ch), nn.ReLU(),
        )
        self.body = nn.Sequential(
            ResBlock(ch), ResBlock(ch), ResBlock(ch), ResBlock(ch),
        )
        self.pool = nn.AdaptiveAvgPool1d(8)
        head_in = ch * 8 + emb_dim + 2
        self.head = nn.Sequential(
            nn.Linear(head_in, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.05),
            nn.Linear(128, 1),
        )
    def forward(self, seq, lid, meta):
        x = self.stem(seq.unsqueeze(1))
        x = self.body(x)
        x = self.pool(x).flatten(1)
        feat = torch.cat([x, self.emb(lid), meta[:, 1:]], 1)
        return self.head(feat).squeeze(1)

# Load model
ckpt = torch.load("experiments/exp011_model.pt", map_location=DEVICE)
model = CurveNet().to(DEVICE)
model.load_state_dict(ckpt["state_dict"])
model.eval()
sigma = ckpt["sigma"]
print(f"Loaded model, global sigma={sigma:.3f}")

# Build eval inputs
eval_data, eval_learner = load_eval()
print(f"Eval curves: {len(eval_data)}")

seqs, metas = [], []
for i, curve in enumerate(eval_data):
    obs_idx, obs_vals = get_observed(curve)
    lid = int(eval_learner[i])
    n = len(obs_vals)
    vals = obs_vals.astype(np.float32)
    if n >= SEQ_LEN:
        seq = vals[-SEQ_LEN:]
    else:
        seq = np.concatenate([np.full(SEQ_LEN - n, vals[0], dtype=np.float32), vals])
    seqs.append(seq)
    metas.append([lid, min(n, 50) / 50.0, float(ANCHORS[obs_idx[-1]]) / 10000.0])

seqs_t = torch.from_numpy(np.stack(seqs)).to(DEVICE)
meta_t = torch.from_numpy(np.array(metas, dtype=np.float32)).to(DEVICE)
lid_t  = meta_t[:, 0].long()

with torch.no_grad():
    preds = model(seqs_t, lid_t, meta_t)

print(f"Predictions: min={preds.min():.4f} max={preds.max():.4f} mean={preds.mean():.4f}")

pmfs = truncnorm_pmf_batch(preds, torch.full_like(preds, sigma)).cpu()
out_path = "submissions/exp011_cnn_sigma013.csv"
make_submission(pmfs, out_path)
print(f"Saved: {out_path}")
