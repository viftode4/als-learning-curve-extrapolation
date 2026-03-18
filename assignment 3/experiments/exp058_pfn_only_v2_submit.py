"""Submit exp058 custom LC-PFN standalone (pure synthetic prior, no CNN)."""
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
MAX_CONTEXT = 50
ANCHORS_f = ANCHORS.astype(np.float32)
LOG_ANCHORS = np.log1p(ANCHORS_f)
LOG_ANCHORS_NORM = LOG_ANCHORS / LOG_ANCHORS[-1]
D_MODEL, NHEAD, NHID, NLAYERS, DROPOUT = 256, 4, 512, 6, 0.15

class CustomLCPFN(nn.Module):
    def __init__(self):
        super().__init__()
        self.context_embed = nn.Sequential(
            nn.Linear(2, D_MODEL), nn.GELU(), nn.Dropout(DROPOUT), nn.Linear(D_MODEL, D_MODEL))
        self.query_embed = nn.Sequential(
            nn.Linear(1, D_MODEL), nn.GELU(), nn.Dropout(DROPOUT), nn.Linear(D_MODEL, D_MODEL))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL, nhead=NHEAD, dim_feedforward=NHID,
            dropout=DROPOUT, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=NLAYERS)
        self.decoder = nn.Sequential(nn.LayerNorm(D_MODEL), nn.Linear(D_MODEL, N_BINS))

    def forward(self, ctx_a, ctx_v, q_a, ctx_mask=None):
        B, S = ctx_a.shape
        ctx_input = torch.stack([ctx_a, ctx_v], dim=-1)
        ctx_emb = self.context_embed(ctx_input)
        if q_a.dim() == 1: q_a = q_a.unsqueeze(-1)
        q_emb = self.query_embed(q_a)
        if q_emb.dim() == 2: q_emb = q_emb.unsqueeze(1)
        seq = torch.cat([ctx_emb, q_emb], dim=1)
        attn_mask = torch.zeros(S + 1, S + 1, device=seq.device)
        attn_mask[:S, S] = float('-inf')
        pad_mask = None
        if ctx_mask is not None:
            pad_mask = torch.cat([ctx_mask, torch.zeros(B, 1, dtype=torch.bool, device=seq.device)], dim=1)
        output = self.encoder(seq, mask=attn_mask, src_key_padding_mask=pad_mask)
        return self.decoder(output[:, -1, :])

pfn = CustomLCPFN().to(DEVICE)
ckpt = torch.load("experiments/exp058_lcpfn.pt", map_location=DEVICE, weights_only=False)
pfn.load_state_dict({k: v.to(DEVICE) for k, v in ckpt["state"].items()})
pfn.eval()
print(f"PFN loaded, cal NLL={ckpt['cal_nll']:.4f}")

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
    target_idx = min(obs_idx[-1] + 16, 136)
    nc = min(n, MAX_CONTEXT)
    ca = torch.zeros(1, MAX_CONTEXT, device=DEVICE)
    cv = torch.zeros(1, MAX_CONTEXT, device=DEVICE)
    cm = torch.ones(1, MAX_CONTEXT, dtype=torch.bool, device=DEVICE)
    ca[0, :nc] = torch.from_numpy(LOG_ANCHORS_NORM[obs_idx[-nc:]].copy())
    cv[0, :nc] = torch.from_numpy(vals[-nc:].copy())
    cm[0, :nc] = False
    qa = torch.tensor([[float(LOG_ANCHORS_NORM[target_idx])]], device=DEVICE)
    with torch.no_grad():
        pmf = torch.softmax(pfn(ca, cv, qa, cm), dim=-1)[0].cpu().numpy()
    pmf = np.clip(pmf, 1e-10, None)
    pmf /= pmf.sum()
    pmfs[i] = pmf
    if (i + 1) % 200 == 0:
        print(f"  [{i+1}/{n_eval}]")

out_path = Path("submissions") / "exp058_lcpfn_only.csv"
make_submission(pmfs, out_path)
print(f"Done! {out_path} ({time.time()-t0:.1f}s)")
