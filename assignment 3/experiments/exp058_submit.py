"""EXP-058 submission: Custom LC-PFN + CNN blend (α=0.95)."""
import sys, time
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from src.data import load_eval, get_observed, ANCHORS, N_BINS
from src.fast_knn import truncnorm_pmf_batch, DEVICE
from src.submit import make_submission

t0 = time.time()
print(f"Device: {DEVICE}")

SEQ_LEN = 50
MAX_CONTEXT = 50
ALPHA = 0.95
ANCHORS_f = ANCHORS.astype(np.float32)
LOG_ANCHORS = np.log1p(ANCHORS_f)
LOG_ANCHORS_NORM = LOG_ANCHORS / LOG_ANCHORS[-1]

# ── CNN ──────────────────────────────────────────────────────────────────
class ResBlock(nn.Module):
    def __init__(self, ch, k=5):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(ch,ch,k,padding=k//2),nn.BatchNorm1d(ch),nn.ReLU(),
                                  nn.Conv1d(ch,ch,k,padding=k//2),nn.BatchNorm1d(ch))
    def forward(self, x): return torch.relu(self.net(x)+x)

class CurveNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(12, 16)
        self.stem = nn.Sequential(nn.Conv1d(1,64,5,padding=2),nn.BatchNorm1d(64),nn.ReLU())
        self.body = nn.Sequential(ResBlock(64),ResBlock(64),ResBlock(64),ResBlock(64))
        self.pool = nn.AdaptiveAvgPool1d(8)
        self.head = nn.Sequential(nn.Linear(64*8+16+2,256),nn.ReLU(),nn.Dropout(0.1),
                                  nn.Linear(256,128),nn.ReLU(),nn.Dropout(0.05),nn.Linear(128,1))
    def forward(self,seq,lid,meta):
        x=self.stem(seq.unsqueeze(1));x=self.body(x);x=self.pool(x).flatten(1)
        return self.head(torch.cat([x,self.emb(lid),meta[:,1:]],1)).squeeze(1)

ckpt = torch.load("experiments/exp055_weights.pt", map_location=DEVICE, weights_only=False)
cnn_models = []
for state in ckpt["cnn_states"]:
    m = CurveNet().to(DEVICE); m.load_state_dict(state); m.eval()
    cnn_models.append(m)
cnn_sigma = ckpt.get("cnn_sigma", 0.011)
print(f"CNN: {len(cnn_models)} models, σ={cnn_sigma}")

# ── PFN ──────────────────────────────────────────────────────────────────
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
pfn_ckpt = torch.load("experiments/exp058_lcpfn.pt", map_location=DEVICE, weights_only=False)
pfn.load_state_dict({k: v.to(DEVICE) for k, v in pfn_ckpt["state"].items()})
pfn.eval()
print(f"PFN loaded, cal NLL={pfn_ckpt['cal_nll']:.4f}")

# ── Generate submission ──────────────────────────────────────────────────
print(f"\nGenerating submission (α={ALPHA})...")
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

    # CNN
    raw = vals[-SEQ_LEN:]
    if len(raw) < SEQ_LEN:
        raw = np.concatenate([np.full(SEQ_LEN - len(raw), raw[0], np.float32), raw])
    seq = torch.from_numpy(raw).unsqueeze(0).to(DEVICE)
    meta = torch.tensor([[lid, min(n,50)/50.0, float(ANCHORS_f[obs_idx[-1]])/10000.0]], device=DEVICE)
    lid_t = torch.tensor([lid], dtype=torch.long, device=DEVICE)
    lv = torch.tensor([float(raw[-1])], device=DEVICE)
    with torch.no_grad():
        delta = torch.stack([m(seq, lid_t, meta) for m in cnn_models]).mean(0)
    cnn_pmf = truncnorm_pmf_batch(lv + delta, torch.full_like(lv, cnn_sigma))[0].cpu().numpy()

    # PFN
    nc = min(n, MAX_CONTEXT)
    ca = torch.zeros(1, MAX_CONTEXT, device=DEVICE)
    cv = torch.zeros(1, MAX_CONTEXT, device=DEVICE)
    cm = torch.ones(1, MAX_CONTEXT, dtype=torch.bool, device=DEVICE)
    ca[0, :nc] = torch.from_numpy(LOG_ANCHORS_NORM[obs_idx[-nc:]].copy())
    cv[0, :nc] = torch.from_numpy(vals[-nc:].copy())
    cm[0, :nc] = False
    qa = torch.tensor([[float(LOG_ANCHORS_NORM[target_idx])]], device=DEVICE)
    with torch.no_grad():
        pfn_pmf = torch.softmax(pfn(ca, cv, qa, cm), dim=-1)[0].cpu().numpy()

    # Blend
    log_ens = ALPHA * np.log(cnn_pmf + 1e-30) + (1 - ALPHA) * np.log(pfn_pmf + 1e-30)
    ens = np.exp(log_ens - log_ens.max())
    ens /= ens.sum()
    pmfs[i] = ens

    if (i + 1) % 200 == 0:
        print(f"  [{i+1}/{n_eval}]")

out_dir = Path("submissions")
out_dir.mkdir(parents=True, exist_ok=True)
out_path = out_dir / "exp058_lcpfn_blend_a095.csv"
make_submission(pmfs, out_path)
print(f"\nDone! Submission: {out_path}")
print(f"Time: {time.time()-t0:.1f}s")
