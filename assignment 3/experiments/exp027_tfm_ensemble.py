"""
EXP-027: 3-seed transformer ensemble.

Same fast architecture (d=128, 4 layers) but trained 3 times with different
random seeds. PMFs averaged geometrically. Expected improvement: -0.03 to -0.05 NLL.

Also adds two improvements over EXP-022:
1. Gaussian-smoothed training targets (instead of one-hot bin):
   avoids overconfident single-bin predictions, better calibrated PMF.
2. Slightly wider model (d_model=160) — more capacity, still fast.

Target: push from 3.646 toward 3.5.
"""
import sys, time, math
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from src.data import load_train, ANCHORS, N_BINS
from src.fast_knn import compute_nll, DEVICE

t0 = time.time()
ANCHORS_f  = ANCHORS.astype(np.float32)
LOG_ANCH   = np.log1p(ANCHORS).astype(np.float32)
LOG_ANCH_N = LOG_ANCH / LOG_ANCH[-1]

MAX_CTX    = 50
D_MODEL    = 160          # slightly wider than EXP-022 (128)
N_HEADS    = 4
N_LAYERS   = 4
DIM_FF     = 320
DROPOUT    = 0.1
BATCH_SIZE = 512
N_EPOCHS   = 60
LR         = 3e-4
N_SEEDS    = 3
LABEL_SIGMA = 2.0         # Gaussian smoothing in bins (std=2 bins = 0.002 error rate)

print(f"Device: {DEVICE}")
data, learner = load_train()

rng = np.random.default_rng(42)
train_idx, cal_idx, test_idx = [], [], []
for lid in range(12):
    mask = np.where(learner == lid)[0]
    perm = rng.permutation(mask)
    n = len(perm); nt = int(n * 0.15)
    test_idx.extend(perm[:nt]); cal_idx.extend(perm[nt:2*nt]); train_idx.extend(perm[2*nt:])
train_idx, cal_idx, test_idx = map(np.array, [train_idx, cal_idx, test_idx])


class LCDataset(Dataset):
    def __init__(self, curve_indices, multi_truncate=True):
        self.examples = []
        for ci in curve_indices:
            curve = data[ci]
            valid = np.where(~np.isnan(curve))[0]
            if len(valid) < 17: continue
            lid = int(learner[ci])
            vals = curve[valid].astype(np.float32)
            if multi_truncate:
                ep_min = max(16, len(valid) - MAX_CTX)
                ep_max = len(valid) - 16
                step = max(1, (ep_max - ep_min) // 8)
                ep_range = list(range(ep_min, ep_max + 1, step))
                if ep_max not in ep_range: ep_range.append(ep_max)
            else:
                ep_range = [len(valid) - 16]
            for ep in ep_range:
                kept = valid[:ep]; ti = kept[-1] + 16
                if ti >= 137 or np.isnan(curve[ti]): continue
                ctx_n = min(ep, MAX_CTX)
                ctx_idx = kept[-ctx_n:]
                ctx_x = LOG_ANCH_N[ctx_idx]
                ctx_y = vals[max(0, ep - ctx_n):ep]
                tgt_x = LOG_ANCH_N[ti]
                tgt_y = float(curve[ti])
                self.examples.append((lid, ctx_x, ctx_y, tgt_x, tgt_y))

    def __len__(self): return len(self.examples)
    def __getitem__(self, idx): return self.examples[idx]


def collate_fn(batch):
    lids, ctx_xs, ctx_ys, tgt_xs, tgt_ys = zip(*batch)
    lengths = [len(x) for x in ctx_xs]
    max_len = max(lengths)
    ctx_x_pad = torch.zeros(len(batch), max_len)
    ctx_y_pad = torch.zeros(len(batch), max_len)
    pad_mask  = torch.ones(len(batch), max_len, dtype=torch.bool)
    for i, (cx, cy, L) in enumerate(zip(ctx_xs, ctx_ys, lengths)):
        ctx_x_pad[i, :L] = torch.from_numpy(cx)
        ctx_y_pad[i, :L] = torch.from_numpy(cy)
        pad_mask[i, :L]  = False
    return (torch.tensor(lids, dtype=torch.long),
            ctx_x_pad, ctx_y_pad, pad_mask,
            torch.tensor(tgt_xs, dtype=torch.float32),
            torch.tensor(tgt_ys, dtype=torch.float32),
            torch.tensor(lengths, dtype=torch.long))


print("Building datasets...")
train_ds = LCDataset(train_idx, multi_truncate=True)
cal_ds   = LCDataset(cal_idx,   multi_truncate=False)
test_ds  = LCDataset(test_idx,  multi_truncate=False)
print(f"  Train={len(train_ds)}, Cal={len(cal_ds)}, Test={len(test_ds)}")

train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                      collate_fn=collate_fn, num_workers=0,
                      pin_memory=(DEVICE.type == "cuda"))
cal_dl   = DataLoader(cal_ds, batch_size=1024, shuffle=False,
                      collate_fn=collate_fn, num_workers=0)
test_dl  = DataLoader(test_ds, batch_size=1024, shuffle=False,
                      collate_fn=collate_fn, num_workers=0)


# Gaussian-smoothed target: place a narrow Gaussian around true bin
_bin_centers = torch.arange(N_BINS, dtype=torch.float32, device=DEVICE)

def make_smooth_targets(tgt_y, sigma_bins=LABEL_SIGMA):
    """Returns soft target distribution: Gaussian centered at true bin."""
    bin_idx = (tgt_y * N_BINS).clamp(0, N_BINS - 1)  # (N,) float
    diff = _bin_centers.unsqueeze(0) - bin_idx.unsqueeze(1)  # (N, 1000)
    log_target = -0.5 * (diff / sigma_bins) ** 2
    return F.log_softmax(log_target, dim=-1)  # log-normalized


class LCTransformer(nn.Module):
    def __init__(self, n_learners=12, d_model=D_MODEL, n_head=N_HEADS,
                 n_layers=N_LAYERS, dim_ff=DIM_FF, n_bins=N_BINS, dropout=DROPOUT):
        super().__init__()
        self.xy_enc = nn.Linear(2, d_model)
        self.lid_emb = nn.Embedding(n_learners, d_model)
        self.xt_enc = nn.Linear(1, d_model)
        self.query_sentinel = nn.Parameter(torch.zeros(d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_head, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(enc_layer, n_layers)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, n_bins))
        nn.init.zeros_(self.head[-1].bias)
        nn.init.normal_(self.head[-1].weight, std=0.01)

    def forward(self, lid, ctx_x, ctx_y, pad_mask, tgt_x):
        N, L = ctx_x.shape
        xy = torch.stack([ctx_x, ctx_y], dim=-1)
        ctx_tok = self.xy_enc(xy) + self.lid_emb(lid).unsqueeze(1)
        lid_feat = self.lid_emb(lid)
        tgt_tok = (self.xt_enc(tgt_x.unsqueeze(-1))
                   + self.query_sentinel + lid_feat).unsqueeze(1)
        tokens = torch.cat([ctx_tok, tgt_tok], dim=1)
        q_mask = torch.zeros(N, 1, dtype=torch.bool, device=lid.device)
        out = self.transformer(tokens, src_key_padding_mask=torch.cat([pad_mask, q_mask], dim=1))
        return self.head(out[:, -1])


def eval_nll(model, dl):
    model.eval()
    all_pmfs, all_tgt = [], []
    with torch.no_grad():
        for lid, ctx_x, ctx_y, pmask, tgt_x, tgt_y, _ in dl:
            lid, ctx_x, ctx_y, pmask, tgt_x = [t.to(DEVICE) for t in [lid, ctx_x, ctx_y, pmask, tgt_x]]
            pmf = torch.softmax(model(lid, ctx_x, ctx_y, pmask, tgt_x), dim=-1)
            all_pmfs.append(pmf); all_tgt.append(tgt_y.to(DEVICE))
    med, mean, _ = compute_nll(torch.cat(all_pmfs), torch.cat(all_tgt))
    return med, mean


def train_one(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    model = LCTransformer().to(DEVICE)
    if seed == 0:
        n_params = sum(p.numel() for p in model.parameters())
        print(f"  Model params: {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=N_EPOCHS)

    best_nll = 999; best_st = None; no_imp = 0
    for epoch in range(N_EPOCHS):
        model.train()
        total_loss = 0; n_batch = 0
        for lid, ctx_x, ctx_y, pmask, tgt_x, tgt_y, _ in train_dl:
            lid, ctx_x, ctx_y, pmask, tgt_x, tgt_y = [t.to(DEVICE) for t in [lid, ctx_x, ctx_y, pmask, tgt_x, tgt_y]]
            logits = model(lid, ctx_x, ctx_y, pmask, tgt_x)
            # Gaussian-smoothed KL loss instead of one-hot cross-entropy
            log_soft = F.log_softmax(logits, dim=-1)
            log_target = make_smooth_targets(tgt_y)
            loss = -(torch.exp(log_target) * log_soft).sum(dim=-1).mean()
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += loss.item(); n_batch += 1
        sch.step()

        if (epoch + 1) % 5 == 0 or epoch == 0:
            cal_med, _ = eval_nll(model, cal_dl)
            marker = ""
            if cal_med < best_nll:
                best_nll = cal_med
                best_st = {k: v.clone() for k, v in model.state_dict().items()}
                no_imp = 0; marker = "  *"
            else:
                no_imp += 1
            print(f"    ep {epoch+1:3d}: train={total_loss/n_batch:.4f}  cal_NLL={cal_med:.4f}{marker}")
            if no_imp >= 5:
                print("    Early stop"); break

    model.load_state_dict(best_st)
    return model


print(f"\n--- Training {N_SEEDS} transformers (d={D_MODEL}, 4 layers, Gaussian targets) ---")
models = []
for seed in range(N_SEEDS):
    print(f"\nSeed {seed}:")
    m = train_one(seed)
    cal_med, _ = eval_nll(m, cal_dl)
    te_med, _  = eval_nll(m, test_dl)
    print(f"  cal_NLL={cal_med:.4f}  test_NLL={te_med:.4f}")
    models.append(m)

# Ensemble: average log-probs
print("\n--- Ensemble evaluation ---")
def eval_ensemble(dl):
    for m in models: m.eval()
    all_pmfs, all_tgt = [], []
    with torch.no_grad():
        for lid, ctx_x, ctx_y, pmask, tgt_x, tgt_y, _ in dl:
            lid, ctx_x, ctx_y, pmask, tgt_x = [t.to(DEVICE) for t in [lid, ctx_x, ctx_y, pmask, tgt_x]]
            log_pmfs = [torch.log_softmax(m(lid, ctx_x, ctx_y, pmask, tgt_x), dim=-1) for m in models]
            ens_pmf  = torch.softmax(torch.stack(log_pmfs).mean(0), dim=-1)
            all_pmfs.append(ens_pmf); all_tgt.append(tgt_y.to(DEVICE))
    return compute_nll(torch.cat(all_pmfs), torch.cat(all_tgt))

cal_med, cal_mean = eval_ensemble(cal_dl)
te_med, te_mean   = eval_ensemble(test_dl)
print(f"Ensemble cal  NLL: median={cal_med:.4f}  mean={cal_mean:.4f}")
print(f"Ensemble test NLL: median={te_med:.4f}   mean={te_mean:.4f}")
print(f"EXP-022 single:    median=3.5987 (cal)  3.6456 (test)")
print(f"Improvement: {te_med - 3.6456:+.4f}")

torch.save({"states": [m.state_dict() for m in models], "n_params": D_MODEL},
           "experiments/exp027_model.pt")
print(f"\nSaved: experiments/exp027_model.pt")
print(f"Total time: {time.time()-t0:.0f}s")
