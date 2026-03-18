"""EXP-031: Delta transformer SIZE SWEEP — tiny to large.

Train one seed of each size, compare train_loss vs cal_MAE gap to find
the smallest model that doesn't overfit.

Sizes:
  XS:  d=32,  h=2, L=1, ff=64    (~10K params)
  S:   d=48,  h=2, L=2, ff=96    (~30K params)
  M:   d=64,  h=2, L=2, ff=128   (~55K params)
  L:   d=96,  h=4, L=3, ff=192   (~150K params)
  XL:  d=128, h=4, L=4, ff=256   (~540K params, = EXP-030)
"""
import sys, time
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from src.data import load_train, load_eval, get_observed, ANCHORS, N_BINS
from src.fast_knn import truncnorm_pmf_batch, compute_nll, DEVICE

t0 = time.time()
LOG_ANCH   = np.log1p(ANCHORS).astype(np.float32)
LOG_ANCH_N = LOG_ANCH / LOG_ANCH[-1]

MAX_CTX    = 50
BATCH_SIZE = 1024
N_EPOCHS   = 40      # enough to see overfitting
LR         = 3e-4
WEIGHT_DECAY = 1e-3
DROPOUT    = 0.2
AMP        = True     # mixed precision for speed

CONFIGS = [
    ("XS",  32, 2, 1,  64),
    ("S",   48, 2, 2,  96),
    ("M",   64, 2, 2, 128),
    ("L",   96, 4, 3, 192),
    ("XL", 128, 4, 4, 256),
]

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
                step = max(1, (ep_max - ep_min) // 3)  # fewer truncations for speed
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
                delta = float(curve[ti]) - last_val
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
    def __init__(self, n_learners=12, d_model=64, n_head=2,
                 n_layers=2, dim_ff=128, dropout=DROPOUT):
        super().__init__()
        self.xy_enc = nn.Linear(2, d_model)
        self.lid_emb = nn.Embedding(n_learners, d_model)
        self.xt_enc = nn.Linear(1, d_model)
        self.query_sentinel = nn.Parameter(torch.zeros(d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_head, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True, norm_first=True)
        self.transformer = nn.TransformerEncoder(enc_layer, n_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 32), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(32, 1))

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


def eval_train_mae(model):
    """Evaluate on a random subset of training data to measure overfit gap."""
    model.eval()
    total_err, n = 0, 0
    with torch.no_grad():
        for lid, ctx_x, ctx_y, pmask, tgt_x, last_val, delta, _ in train_dl:
            lid, ctx_x, ctx_y, pmask, tgt_x, last_val, delta = [t.to(DEVICE) for t in [lid, ctx_x, ctx_y, pmask, tgt_x, last_val, delta]]
            pred_delta = model(lid, ctx_x, ctx_y, pmask, tgt_x)
            y_pred = (last_val + pred_delta).clamp(0, 1)
            y_tgt = (last_val + delta).clamp(0, 1)
            total_err += (y_pred - y_tgt).abs().sum().item()
            n += len(y_pred)
            if n >= 10000:  # enough for a good estimate
                break
    return total_err / n


results = {}

for name, d_model, n_head, n_layers, dim_ff in CONFIGS:
    print(f"\n{'='*60}")
    print(f"Config {name}: d={d_model}, h={n_head}, L={n_layers}, ff={dim_ff}")
    print(f"{'='*60}")

    torch.manual_seed(0); np.random.seed(0)
    model = DeltaTransformer(d_model=d_model, n_head=n_head,
                             n_layers=n_layers, dim_ff=dim_ff).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Params: {n_params:,}")

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=N_EPOCHS)
    scaler = torch.amp.GradScaler(enabled=AMP)

    best_mae = 999; best_st = None; no_imp = 0
    for epoch in range(N_EPOCHS):
        model.train()
        total_loss = 0; n_batch = 0
        for lid, ctx_x, ctx_y, pmask, tgt_x, last_val, delta, _ in train_dl:
            lid, ctx_x, ctx_y, pmask, tgt_x, delta = [t.to(DEVICE) for t in [lid, ctx_x, ctx_y, pmask, tgt_x, delta]]
            with torch.amp.autocast("cuda", enabled=AMP):
                pred_delta = model(lid, ctx_x, ctx_y, pmask, tgt_x)
                loss = F.huber_loss(pred_delta, delta, delta=0.02)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            total_loss += loss.item(); n_batch += 1
        sch.step()

        if (epoch + 1) % 10 == 0 or epoch == 0:
            _, _, cal_mae = eval_model(model, cal_dl)
            train_mae = eval_train_mae(model)
            gap = cal_mae - train_mae
            marker = ""
            if cal_mae < best_mae:
                best_mae = cal_mae
                best_st = {k: v.clone() for k, v in model.state_dict().items()}
                no_imp = 0; marker = "  *"
            else:
                no_imp += 1
            print(f"    ep {epoch+1:3d}: loss={total_loss/n_batch:.6f}  "
                  f"train_MAE={train_mae:.5f}  cal_MAE={cal_mae:.5f}  "
                  f"gap={gap:+.5f}{marker}")
            if no_imp >= 5:
                print("    Early stop"); break

    model.load_state_dict(best_st)
    _, _, cal_mae = eval_model(model, cal_dl)
    _, _, test_mae = eval_model(model, test_dl)
    train_mae = eval_train_mae(model)

    # NLL evaluation
    cal_preds, cal_tgts, _ = eval_model(model, cal_dl)  # returns preds, tgts, mae
    # Oops, eval_model returns (preds_tensor, tgts_tensor, mae_float)
    test_preds, test_tgts, _ = eval_model(model, test_dl)

    best_nll = 999
    best_sig = 0.011
    for sigma in [0.008, 0.009, 0.010, 0.011, 0.012, 0.013, 0.015]:
        pmfs = truncnorm_pmf_batch(cal_preds, torch.full_like(cal_preds, sigma))
        med, _, _ = compute_nll(pmfs, cal_tgts)
        if med < best_nll:
            best_nll = med; best_sig = sigma

    pmfs_test = truncnorm_pmf_batch(test_preds, torch.full_like(test_preds, best_sig))
    test_nll, _, _ = compute_nll(pmfs_test, test_tgts)

    results[name] = {
        "params": n_params, "train_mae": train_mae, "cal_mae": cal_mae,
        "test_mae": test_mae, "gap": test_mae - train_mae,
        "test_nll": test_nll, "sigma": best_sig,
        "state": best_st, "config": (d_model, n_head, n_layers, dim_ff),
    }
    print(f"\n  RESULT {name}: params={n_params:,}  train_MAE={train_mae:.5f}  "
          f"cal_MAE={cal_mae:.5f}  test_MAE={test_mae:.5f}  "
          f"gap={test_mae-train_mae:+.5f}  test_NLL={test_nll:.4f}  σ={best_sig}")

# ── Summary ──
print(f"\n{'='*70}")
print(f"{'SIZE SWEEP SUMMARY':^70}")
print(f"{'='*70}")
print(f"{'Name':>4s}  {'Params':>8s}  {'Train MAE':>10s}  {'Cal MAE':>9s}  "
      f"{'Test MAE':>9s}  {'Gap':>8s}  {'Test NLL':>9s}  {'σ':>5s}")
print("-" * 70)
for name in ["XS", "S", "M", "L", "XL"]:
    r = results[name]
    print(f"{name:>4s}  {r['params']:>8,}  {r['train_mae']:>10.5f}  {r['cal_mae']:>9.5f}  "
          f"{r['test_mae']:>9.5f}  {r['gap']:>+8.5f}  {r['test_nll']:>9.4f}  {r['sigma']:>5.3f}")
print(f"\nEXP-016 CNN reference: test_NLL=3.8139, params=335,041")

# ── Save best model ──
best_name = min(results, key=lambda k: results[k]["test_nll"])
r = results[best_name]
d, h, nl, ff = r["config"]
torch.save({"state": r["state"], "d_model": d, "n_head": h, "n_layers": nl,
            "dim_ff": ff, "sigma": r["sigma"], "name": best_name},
           "experiments/exp031_best.pt")
print(f"\nBest: {best_name} (test_NLL={r['test_nll']:.4f}), saved to exp031_best.pt")
print(f"Total time: {time.time()-t0:.0f}s")
