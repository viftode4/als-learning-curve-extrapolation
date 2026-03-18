"""EXP-030: Delta-prediction transformer + truncated Gaussian.

Key insight: EXP-016 CNN generalizes (3.837 Kaggle) because it:
1. Predicts DELTA (y_target - last_val) not absolute value
2. Uses truncated Gaussian PMF with calibrated global sigma

The EXP-022 transformer overfits (4.496 Kaggle) because it:
1. Predicts absolute PMF over 1000 bins → too many degrees of freedom
2. Memorizes training distribution patterns

Fix: Make transformer predict delta (single scalar) like the CNN,
then apply truncated Gaussian with global sigma calibration.
This gives the transformer's representational power with the CNN's
regularization approach.

Architecture: same transformer encoder, but head outputs 1 value (delta)
instead of 1000 bins. Loss = Huber on delta.
"""
import sys, time, math
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from src.data import load_train, load_eval, get_observed, ANCHORS, N_BINS
from src.fast_knn import truncnorm_pmf_batch, compute_nll, DEVICE
from src.submit import make_submission

t0 = time.time()
ANCHORS_f  = ANCHORS.astype(np.float32)
LOG_ANCH   = np.log1p(ANCHORS).astype(np.float32)
LOG_ANCH_N = LOG_ANCH / LOG_ANCH[-1]

MAX_CTX    = 50
D_MODEL    = 128
N_HEADS    = 4
N_LAYERS   = 4
DIM_FF     = 256
DROPOUT    = 0.15   # slightly higher than EXP-022's 0.1
BATCH_SIZE = 512
N_EPOCHS   = 60
LR         = 3e-4
N_SEEDS    = 3      # ensemble 3 models
WEIGHT_DECAY = 1e-3  # stronger regularization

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
                last_val = float(ctx_y[-1])
                delta = float(curve[ti]) - last_val  # TARGET: delta
                self.examples.append((lid, ctx_x, ctx_y, tgt_x, last_val, delta))

    def __len__(self): return len(self.examples)
    def __getitem__(self, idx): return self.examples[idx]


def collate_fn(batch):
    lids, ctx_xs, ctx_ys, tgt_xs, last_vals, deltas = zip(*batch)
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
            torch.tensor(last_vals, dtype=torch.float32),
            torch.tensor(deltas, dtype=torch.float32),
            torch.tensor(lengths, dtype=torch.long))


print("Building datasets...")
train_ds = LCDataset(train_idx, multi_truncate=True)
cal_ds   = LCDataset(cal_idx,   multi_truncate=False)
test_ds  = LCDataset(test_idx,  multi_truncate=False)
print(f"  Train={len(train_ds)}, Cal={len(cal_ds)}, Test={len(test_ds)}")

train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                      collate_fn=collate_fn, num_workers=0, pin_memory=(DEVICE.type == "cuda"))
cal_dl   = DataLoader(cal_ds, batch_size=1024, shuffle=False, collate_fn=collate_fn, num_workers=0)
test_dl  = DataLoader(test_ds, batch_size=1024, shuffle=False, collate_fn=collate_fn, num_workers=0)


class DeltaTransformer(nn.Module):
    """Transformer that predicts delta (scalar) instead of PMF."""
    def __init__(self, n_learners=12, d_model=D_MODEL, n_head=N_HEADS,
                 n_layers=N_LAYERS, dim_ff=DIM_FF, dropout=DROPOUT):
        super().__init__()
        self.xy_enc = nn.Linear(2, d_model)
        self.lid_emb = nn.Embedding(n_learners, d_model)
        self.xt_enc = nn.Linear(1, d_model)
        self.query_sentinel = nn.Parameter(torch.zeros(d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_head, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(enc_layer, n_layers)
        # Single scalar output (delta) instead of 1000 bins
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, 1))

    def forward(self, lid, ctx_x, ctx_y, pad_mask, tgt_x):
        N, L = ctx_x.shape
        xy = torch.stack([ctx_x, ctx_y], dim=-1)
        ctx_tok = self.xy_enc(xy) + self.lid_emb(lid).unsqueeze(1)
        lid_feat = self.lid_emb(lid)
        tgt_tok = (self.xt_enc(tgt_x.unsqueeze(-1)) + self.query_sentinel + lid_feat).unsqueeze(1)
        tokens = torch.cat([ctx_tok, tgt_tok], dim=1)
        q_mask = torch.zeros(N, 1, dtype=torch.bool, device=lid.device)
        out = self.transformer(tokens, src_key_padding_mask=torch.cat([pad_mask, q_mask], dim=1))
        return self.head(out[:, -1]).squeeze(-1)


def eval_model(model, dl):
    model.eval()
    all_preds, all_tgt = [], []
    with torch.no_grad():
        for lid, ctx_x, ctx_y, pmask, tgt_x, last_val, delta, _ in dl:
            lid, ctx_x, ctx_y, pmask, tgt_x, last_val = [t.to(DEVICE) for t in [lid, ctx_x, ctx_y, pmask, tgt_x, last_val]]
            pred_delta = model(lid, ctx_x, ctx_y, pmask, tgt_x)
            y_pred = (last_val + pred_delta).clamp(0, 1)
            all_preds.append(y_pred)
            all_tgt.append((last_val + delta.to(DEVICE)).clamp(0, 1))
    preds = torch.cat(all_preds)
    tgts = torch.cat(all_tgt)
    mae = (preds - tgts).abs().mean().item()
    return preds, tgts, mae


def train_one(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    model = DeltaTransformer().to(DEVICE)
    if seed == 0:
        n_params = sum(p.numel() for p in model.parameters())
        print(f"  Model params: {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=N_EPOCHS)

    best_mae = 999; best_st = None; no_imp = 0
    for epoch in range(N_EPOCHS):
        model.train()
        total_loss = 0; n_batch = 0
        for lid, ctx_x, ctx_y, pmask, tgt_x, last_val, delta, _ in train_dl:
            lid, ctx_x, ctx_y, pmask, tgt_x, delta = [t.to(DEVICE) for t in [lid, ctx_x, ctx_y, pmask, tgt_x, delta]]
            pred_delta = model(lid, ctx_x, ctx_y, pmask, tgt_x)
            loss = F.huber_loss(pred_delta, delta, delta=0.02)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += loss.item(); n_batch += 1
        sch.step()

        if (epoch + 1) % 5 == 0 or epoch == 0:
            _, _, cal_mae = eval_model(model, cal_dl)
            marker = ""
            if cal_mae < best_mae:
                best_mae = cal_mae
                best_st = {k: v.clone() for k, v in model.state_dict().items()}
                no_imp = 0; marker = "  *"
            else:
                no_imp += 1
            print(f"    ep {epoch+1:3d}: loss={total_loss/n_batch:.6f}  cal_MAE={cal_mae:.5f}{marker}")
            if no_imp >= 5:
                print("    Early stop"); break

    model.load_state_dict(best_st)
    return model


print(f"\n--- Training {N_SEEDS} delta transformers ---")
models = []
for seed in range(N_SEEDS):
    print(f"\nSeed {seed}:")
    m = train_one(seed)
    _, _, cal_mae = eval_model(m, cal_dl)
    _, _, test_mae = eval_model(m, test_dl)
    print(f"  cal_MAE={cal_mae:.5f}  test_MAE={test_mae:.5f}")
    models.append(m)

# ── Ensemble evaluation ──
print("\n--- Ensemble evaluation ---")
def eval_ensemble(dl):
    for m in models: m.eval()
    all_preds, all_tgt = [], []
    with torch.no_grad():
        for lid, ctx_x, ctx_y, pmask, tgt_x, last_val, delta, _ in dl:
            lid, ctx_x, ctx_y, pmask, tgt_x, last_val = [t.to(DEVICE) for t in [lid, ctx_x, ctx_y, pmask, tgt_x, last_val]]
            pred_deltas = [m(lid, ctx_x, ctx_y, pmask, tgt_x) for m in models]
            ens_delta = torch.stack(pred_deltas).mean(0)
            y_pred = (last_val + ens_delta).clamp(0, 1)
            all_preds.append(y_pred)
            all_tgt.append((last_val + delta.to(DEVICE)).clamp(0, 1))
    return torch.cat(all_preds), torch.cat(all_tgt)

cal_preds, cal_tgts = eval_ensemble(cal_dl)
test_preds, test_tgts = eval_ensemble(test_dl)
print(f"Ensemble MAE: cal={( cal_preds - cal_tgts).abs().mean():.5f}  test={(test_preds - test_tgts).abs().mean():.5f}")

# ── Sigma calibration ──
print("\nSigma calibration on cal set:")
best_sigma = (999, 0.011)
for sigma in [0.008, 0.009, 0.010, 0.011, 0.012, 0.013, 0.015]:
    pmfs = truncnorm_pmf_batch(cal_preds, torch.full_like(cal_preds, sigma))
    med, mean, _ = compute_nll(pmfs, cal_tgts)
    marker = ""
    if med < best_sigma[0]:
        best_sigma = (med, sigma)
        marker = " *"
    print(f"  σ={sigma:.3f}  cal NLL: median={med:.4f}  mean={mean:.4f}{marker}")

sigma_best = best_sigma[1]
pmfs_test = truncnorm_pmf_batch(test_preds, torch.full_like(test_preds, sigma_best))
med, mean, _ = compute_nll(pmfs_test, test_tgts)
print(f"\nTest NLL (σ={sigma_best}): median={med:.4f}  mean={mean:.4f}")
print(f"EXP-016 CNN reference:     median=3.8139")

# ── Save model ──
torch.save({"states": [m.state_dict() for m in models], "sigma": sigma_best,
            "d_model": D_MODEL, "n_seeds": N_SEEDS},
           "experiments/exp030_model.pt")
print(f"\nSaved: experiments/exp030_model.pt")

# ── Generate eval submission ──
print("\nGenerating eval submission...")
eval_data, eval_learner = load_eval()
for m in models: m.eval()
all_preds_eval = []
with torch.no_grad():
    for i in range(len(eval_data)):
        curve = eval_data[i]
        obs_idx, obs_vals = get_observed(curve)
        lid = int(eval_learner[i])
        if len(obs_idx) < 1:
            all_preds_eval.append(0.5)
            continue
        ctx_n = min(len(obs_idx), MAX_CTX)
        ctx_idx = obs_idx[-ctx_n:]
        ctx_x = torch.from_numpy(LOG_ANCH_N[ctx_idx].astype(np.float32)).unsqueeze(0).to(DEVICE)
        ctx_y = torch.from_numpy(obs_vals[-ctx_n:].astype(np.float32)).unsqueeze(0).to(DEVICE)
        pad_mask = torch.zeros(1, ctx_n, dtype=torch.bool, device=DEVICE)
        tgt_idx = min(obs_idx[-1] + 16, len(ANCHORS) - 1)
        tgt_x = torch.tensor([LOG_ANCH_N[tgt_idx]], device=DEVICE)
        lid_t = torch.tensor([lid], dtype=torch.long, device=DEVICE)
        last_val = float(obs_vals[-1])
        pred_deltas = [m(lid_t, ctx_x, ctx_y, pad_mask, tgt_x).item() for m in models]
        y_pred = np.clip(last_val + np.mean(pred_deltas), 0, 1)
        all_preds_eval.append(y_pred)

preds_eval = torch.tensor(all_preds_eval, device=DEVICE)
pmfs_eval = truncnorm_pmf_batch(preds_eval, torch.full_like(preds_eval, sigma_best)).cpu().numpy()
make_submission(pmfs_eval, f"submissions/exp030_tfm_delta_s{int(sigma_best*1000):03d}.csv")

print(f"\nTotal time: {time.time()-t0:.0f}s")
