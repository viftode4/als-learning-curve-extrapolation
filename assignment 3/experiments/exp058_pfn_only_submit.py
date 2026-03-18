"""Submit PFN-only predictions (no CNN) using best PFN (exp056, cal NLL 3.98)."""
import sys, time
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from src.data import load_eval, get_observed, ANCHORS, N_BINS
from src.fast_knn import DEVICE
from src.submit import make_submission

t0 = time.time()
print(f"Device: {DEVICE}")

MAX_CONTEXT = 50
ANCHORS_f = ANCHORS.astype(np.float32)
LOG_ANCHORS = np.log1p(ANCHORS_f)
LOG_ANCHORS_NORM = LOG_ANCHORS / LOG_ANCHORS[-1]

# ── PFN architecture (must match exp056) ─────────────────────────────────
class LCPFN(nn.Module):
    def __init__(self, d_model=256, nhead=4, nhid=512, nlayers=6):
        super().__init__()
        self.context_embed = nn.Sequential(nn.Linear(2, d_model), nn.ReLU(), nn.Linear(d_model, d_model))
        self.query_embed = nn.Sequential(nn.Linear(1, d_model), nn.ReLU(), nn.Linear(d_model, d_model))
        self.learner_embed = nn.Embedding(12, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=nhid, dropout=0.1, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=nlayers)
        self.decoder = nn.Linear(d_model, N_BINS)

    def forward(self, ctx_a, ctx_v, q_a, lid):
        ctx_input = torch.stack([ctx_a, ctx_v], dim=-1)
        ctx_emb = self.context_embed(ctx_input)
        q_emb = self.query_embed(q_a.unsqueeze(-1) if q_a.dim() == 1 else q_a)
        if q_emb.dim() == 2: q_emb = q_emb.unsqueeze(1)
        lid_emb = self.learner_embed(lid).unsqueeze(1)
        seq = torch.cat([ctx_emb + lid_emb, q_emb + lid_emb], dim=1)
        output = self.encoder(seq)
        return self.decoder(output[:, -1, :])

pfn = LCPFN().to(DEVICE)
ckpt = torch.load("experiments/exp056_pfn_trained.pt", map_location=DEVICE, weights_only=False)
pfn.load_state_dict({k: v.to(DEVICE) for k, v in ckpt["state"].items()})
pfn.eval()
print(f"PFN loaded, cal NLL={ckpt['cal_nll']:.4f}")

# ── Generate submission ──────────────────────────────────────────────────
print("\nGenerating PFN-only submission...")
eval_data, eval_learner = load_eval()
n_eval = len(eval_data)
pmfs = np.zeros((n_eval, N_BINS), dtype=np.float32)

for i in range(n_eval):
    curve = eval_data[i]
    obs_idx, obs_vals = get_observed(curve)
    lid = int(eval_learner[i])

    if len(obs_idx) < 1:
        pmfs[i] = np.ones(N_BINS) / N_BINS
        continue

    vals = obs_vals.astype(np.float32)
    n = len(vals)
    last_obs_idx = obs_idx[-1]
    target_idx = min(last_obs_idx + 16, 136)

    nc = min(n, MAX_CONTEXT)
    ca = torch.zeros(1, MAX_CONTEXT, device=DEVICE)
    cv = torch.zeros(1, MAX_CONTEXT, device=DEVICE)
    ca[0, :nc] = torch.from_numpy(LOG_ANCHORS_NORM[obs_idx[-nc:]].copy())
    cv[0, :nc] = torch.from_numpy(vals[-nc:].copy())
    qa = torch.tensor([[float(LOG_ANCHORS_NORM[target_idx])]], device=DEVICE)
    lid_t = torch.tensor([lid], dtype=torch.long, device=DEVICE)

    with torch.no_grad():
        logits = pfn(ca, cv, qa, lid_t)
        pmf = torch.softmax(logits, dim=-1)[0].cpu().numpy()

    pmf = np.clip(pmf, 1e-10, None)
    pmf /= pmf.sum()
    pmfs[i] = pmf

    if (i + 1) % 200 == 0:
        print(f"  [{i+1}/{n_eval}]")

out_dir = Path("submissions")
out_dir.mkdir(parents=True, exist_ok=True)
out_path = out_dir / "exp058_pfn_only.csv"
make_submission(pmfs, out_path)
print(f"\nDone! Submission: {out_path}")
print(f"Time: {time.time()-t0:.1f}s")
