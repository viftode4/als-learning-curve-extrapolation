"""Generate EXP-022 Transformer submission."""
import sys
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from src.data import load_eval, get_observed, ANCHORS, N_BINS
from src.fast_knn import DEVICE
from src.submit import make_submission

ANCHORS_f  = ANCHORS.astype(np.float32)
LOG_ANCH   = np.log1p(ANCHORS).astype(np.float32)
LOG_ANCH_N = LOG_ANCH / LOG_ANCH[-1]
MAX_CTX    = 50
D_MODEL    = 128
N_HEADS    = 4
N_LAYERS   = 4
DIM_FF     = 256


class LCTransformer(nn.Module):
    def __init__(self, n_learners=12, d_model=D_MODEL, n_head=N_HEADS,
                 n_layers=N_LAYERS, dim_ff=DIM_FF, n_bins=N_BINS, dropout=0.1):
        super().__init__()
        self.xy_enc  = nn.Linear(2, d_model)
        self.lid_emb = nn.Embedding(n_learners, d_model)
        self.xt_enc  = nn.Linear(1, d_model)
        self.query_sentinel = nn.Parameter(torch.zeros(d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_head, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, n_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, n_bins))
        nn.init.zeros_(self.head[-1].bias)
        nn.init.normal_(self.head[-1].weight, std=0.01)

    def forward(self, lid, ctx_x, ctx_y, pad_mask, tgt_x):
        N, L = ctx_x.shape
        xy = torch.stack([ctx_x, ctx_y], dim=-1)
        ctx_tok = self.xy_enc(xy)
        lid_feat = self.lid_emb(lid).unsqueeze(1)
        ctx_tok = ctx_tok + lid_feat
        tgt_tok = (self.xt_enc(tgt_x.unsqueeze(-1))
                   + self.query_sentinel + lid_feat.squeeze(1))
        tgt_tok = tgt_tok.unsqueeze(1)
        tokens = torch.cat([ctx_tok, tgt_tok], dim=1)
        q_mask = torch.zeros(N, 1, dtype=torch.bool, device=lid.device)
        full_mask = torch.cat([pad_mask, q_mask], dim=1)
        out = self.transformer(tokens, src_key_padding_mask=full_mask)
        return self.head(out[:, -1])


ckpt = torch.load("experiments/exp022_model.pt", map_location=DEVICE)
model = LCTransformer().to(DEVICE)
model.load_state_dict(ckpt["state"])
model.eval()
print(f"Loaded transformer — {ckpt['n_params']:,} params")

eval_data, eval_learner = load_eval()
n_eval = len(eval_data)
print(f"Eval curves: {n_eval}")

pmfs = np.zeros((n_eval, N_BINS), dtype=np.float32)
for i in range(n_eval):
    curve = eval_data[i]
    obs_idx, obs_vals = get_observed(curve)
    lid = int(eval_learner[i])

    if len(obs_idx) < 1:
        pmfs[i] = np.ones(N_BINS) / N_BINS
        continue

    # Context
    ctx_n = min(len(obs_idx), MAX_CTX)
    ctx_idx = obs_idx[-ctx_n:]
    ctx_x_np = LOG_ANCH_N[ctx_idx].astype(np.float32)
    ctx_y_np = obs_vals[-ctx_n:].astype(np.float32)

    # Target: 16 anchors ahead of last observed
    tgt_idx = min(obs_idx[-1] + 16, len(ANCHORS) - 1)
    tgt_x_val = LOG_ANCH_N[tgt_idx]

    ctx_x = torch.from_numpy(ctx_x_np).unsqueeze(0).to(DEVICE)   # (1, L)
    ctx_y = torch.from_numpy(ctx_y_np).unsqueeze(0).to(DEVICE)   # (1, L)
    pad_mask = torch.zeros(1, ctx_n, dtype=torch.bool, device=DEVICE)  # no padding
    tgt_x = torch.tensor([tgt_x_val], device=DEVICE)
    lid_t = torch.tensor([lid], dtype=torch.long, device=DEVICE)

    with torch.no_grad():
        logits = model(lid_t, ctx_x, ctx_y, pad_mask, tgt_x)
    pmfs[i] = torch.softmax(logits.squeeze(), dim=-1).cpu().numpy()

    if i % 100 == 0:
        print(f"  [{i}/{n_eval}]")

make_submission(pmfs, "submissions/exp022_transformer.csv")
