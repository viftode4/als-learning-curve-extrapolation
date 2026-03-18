"""
EXP-022: PFN-style Transformer trained on LCDB11 from scratch.

Inspired by Week 2 lecture (Prior-Fitted Networks, in-context learning):
- Each observed (anchor_normalized, error_rate) pair = one input token
- Variable-length context (all observed anchors, not just last 50)
- Transformer encoder: context tokens → query (target anchor) → PMF over 1000 bins
- NLL training directly (no two-phase; the transformer naturally learns calibrated uncertainty)
- Knows ABSOLUTE position in learning curve (unlike CNN which only sees last 50 points)

Key differences from LCPFN:
- Trained on actual LCDB11 data (not a synthetic prior) → better generalization
- Error rate space directly (no accuracy flip needed)
- Variable context length handled natively by transformer attention
- Learner type as embedding added to each token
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
LOG_ANCH_N = LOG_ANCH / LOG_ANCH[-1]  # normalized to [0, 1]

N_BUCKETS  = N_BINS        # 1000 bins for PMF
MAX_CTX    = 50            # max context length — 50 is enough, keeps VRAM < 2GB
D_MODEL    = 128           # smaller model: trains fast, still captures PFN insight
N_HEADS    = 4
N_LAYERS   = 4
DIM_FF     = 256
DROPOUT    = 0.1
BATCH_SIZE = 512           # fine now that sequences are shorter
N_EPOCHS   = 60
LR         = 3e-4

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
print(f"Split: train={len(train_idx)} cal={len(cal_idx)} test={len(test_idx)}")


class LCDataset(Dataset):
    """Variable-length context dataset for transformer."""
    def __init__(self, curve_indices, multi_truncate=True):
        self.examples = []
        for ci in curve_indices:
            curve = data[ci]
            valid = np.where(~np.isnan(curve))[0]
            if len(valid) < 17:
                continue
            lid = int(learner[ci])
            vals = curve[valid].astype(np.float32)

            # Multi-truncation: sample from possible context lengths
            # Use step=4 for efficiency (reduces dataset from ~1M to ~250k)
            if multi_truncate:
                ep_min = max(16, len(valid) - MAX_CTX)
                ep_max = len(valid) - 16
                step = max(1, (ep_max - ep_min) // 8)  # at most 8 examples per curve
                ep_range = range(ep_min, ep_max + 1, step)
                if ep_max not in ep_range:
                    ep_range = list(ep_range) + [ep_max]
            else:
                ep_range = [len(valid) - 16]

            for ep in ep_range:
                kept = valid[:ep]
                ti = kept[-1] + 16
                if ti >= 137 or np.isnan(curve[ti]):
                    continue

                # Context: normalized anchors + error rates
                ctx_n = min(ep, MAX_CTX)  # truncate to MAX_CTX most recent
                ctx_idx = kept[-ctx_n:]   # anchor indices (up to MAX_CTX)
                ctx_x = LOG_ANCH_N[ctx_idx]     # normalized anchor position (float32)
                ctx_y = vals[max(0, ep - ctx_n):ep]  # error rates

                # Target
                tgt_x = LOG_ANCH_N[ti]           # normalized target anchor position
                tgt_y = float(curve[ti])          # target error rate

                self.examples.append((lid, ctx_x, ctx_y, tgt_x, tgt_y))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        lid, ctx_x, ctx_y, tgt_x, tgt_y = self.examples[idx]
        return lid, ctx_x, ctx_y, tgt_x, tgt_y


def collate_fn(batch):
    """Pad variable-length sequences for batching."""
    lids, ctx_xs, ctx_ys, tgt_xs, tgt_ys = zip(*batch)
    lengths = [len(x) for x in ctx_xs]
    max_len = max(lengths)

    # Pad context sequences
    ctx_x_pad = torch.zeros(len(batch), max_len, dtype=torch.float32)
    ctx_y_pad = torch.zeros(len(batch), max_len, dtype=torch.float32)
    pad_mask = torch.ones(len(batch), max_len, dtype=torch.bool)  # True = ignore

    for i, (cx, cy, L) in enumerate(zip(ctx_xs, ctx_ys, lengths)):
        ctx_x_pad[i, :L] = torch.from_numpy(cx)
        ctx_y_pad[i, :L] = torch.from_numpy(cy)
        pad_mask[i, :L] = False  # False = attend to this position

    lids_t = torch.tensor(lids, dtype=torch.long)
    tgt_xs_t = torch.tensor(tgt_xs, dtype=torch.float32)
    tgt_ys_t = torch.tensor(tgt_ys, dtype=torch.float32)
    lens_t = torch.tensor(lengths, dtype=torch.long)

    return lids_t, ctx_x_pad, ctx_y_pad, pad_mask, tgt_xs_t, tgt_ys_t, lens_t


print("Building datasets...")
tb = time.time()
train_ds = LCDataset(train_idx, multi_truncate=True)
cal_ds   = LCDataset(cal_idx,   multi_truncate=False)
test_ds  = LCDataset(test_idx,  multi_truncate=False)
print(f"  Train={len(train_ds)}, Cal={len(cal_ds)}, Test={len(test_ds)}  ({time.time()-tb:.1f}s)")

train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                      collate_fn=collate_fn, num_workers=0,
                      pin_memory=(DEVICE.type == "cuda"))
cal_dl   = DataLoader(cal_ds,  batch_size=1024, shuffle=False,
                      collate_fn=collate_fn, num_workers=0,
                      pin_memory=(DEVICE.type == "cuda"))
test_dl  = DataLoader(test_ds, batch_size=1024, shuffle=False,
                      collate_fn=collate_fn, num_workers=0,
                      pin_memory=(DEVICE.type == "cuda"))


# ── Model ─────────────────────────────────────────────────────────────────────
class LCTransformer(nn.Module):
    """In-context learning curve extrapolation transformer."""

    def __init__(self, n_learners=12, d_model=D_MODEL, n_head=N_HEADS,
                 n_layers=N_LAYERS, dim_ff=DIM_FF, n_bins=N_BUCKETS,
                 dropout=DROPOUT):
        super().__init__()
        # Input encoders
        # Context: (anchor_norm, error_rate) → d; anchor provides position info
        self.xy_enc  = nn.Linear(2, d_model)
        self.lid_emb = nn.Embedding(n_learners, d_model)
        # Query: target anchor + a learnable "query" sentinel
        self.xt_enc  = nn.Linear(1, d_model)
        self.query_sentinel = nn.Parameter(torch.zeros(d_model))

        # Transformer encoder
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_head, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, n_layers)

        # PMF head
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, n_bins),
        )

        # Initialize head near uniform
        nn.init.zeros_(self.head[-1].bias)
        nn.init.normal_(self.head[-1].weight, std=0.01)

    def forward(self, lid, ctx_x, ctx_y, pad_mask, tgt_x):
        """
        lid:      (N,) int
        ctx_x:    (N, L) float — normalized anchor positions
        ctx_y:    (N, L) float — error rate values
        pad_mask: (N, L) bool — True = padding (ignore)
        tgt_x:    (N,) float — normalized target anchor
        Returns: logits (N, N_BINS) — raw logits for softmax PMF
        """
        N, L = ctx_x.shape

        # Encode context tokens
        xy = torch.stack([ctx_x, ctx_y], dim=-1)  # (N, L, 2)
        ctx_tok = self.xy_enc(xy)                  # (N, L, d)

        # Add learner embedding to context
        lid_feat = self.lid_emb(lid).unsqueeze(1)  # (N, 1, d)
        ctx_tok = ctx_tok + lid_feat                # broadcast (N, L, d)

        # Query token: target anchor + sentinel + learner embedding
        tgt_tok = (self.xt_enc(tgt_x.unsqueeze(-1))
                   + self.query_sentinel
                   + lid_feat.squeeze(1))          # (N, d)
        tgt_tok = tgt_tok.unsqueeze(1)             # (N, 1, d)

        # Concatenate context + query; extend padding mask to include query (not masked)
        tokens  = torch.cat([ctx_tok, tgt_tok], dim=1)   # (N, L+1, d)
        q_mask  = torch.zeros(N, 1, dtype=torch.bool, device=lid.device)
        full_mask = torch.cat([pad_mask, q_mask], dim=1)  # (N, L+1)

        # Transformer
        out = self.transformer(tokens, src_key_padding_mask=full_mask)  # (N, L+1, d)

        # Extract query output → PMF logits
        query_out = out[:, -1]    # (N, d)
        return self.head(query_out)  # (N, n_bins)


# ── Training ──────────────────────────────────────────────────────────────────
def eval_nll(model, dl):
    model.eval()
    all_pmfs = []; all_tgt = []
    with torch.no_grad():
        for lid, ctx_x, ctx_y, pmask, tgt_x, tgt_y, _ in dl:
            lid, ctx_x, ctx_y, pmask, tgt_x = [t.to(DEVICE) for t in [lid, ctx_x, ctx_y, pmask, tgt_x]]
            logits = model(lid, ctx_x, ctx_y, pmask, tgt_x)
            pmf = torch.softmax(logits, dim=-1)  # (N, 1000)
            all_pmfs.append(pmf); all_tgt.append(tgt_y.to(DEVICE))
    pmfs  = torch.cat(all_pmfs)
    tgts  = torch.cat(all_tgt)
    med, mean, _ = compute_nll(pmfs, tgts)
    return med, mean


torch.manual_seed(0)
model = LCTransformer().to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f"\nModel params: {n_params:,}")

opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=N_EPOCHS)

best_nll = 999; best_st = None; no_imp = 0
print(f"\n--- Training Transformer ({N_EPOCHS} epochs, NLL loss) ---")

for epoch in range(N_EPOCHS):
    model.train()
    total_loss = 0; n_batch = 0

    for lid, ctx_x, ctx_y, pmask, tgt_x, tgt_y, _ in train_dl:
        lid, ctx_x, ctx_y, pmask, tgt_x, tgt_y = [
            t.to(DEVICE) for t in [lid, ctx_x, ctx_y, pmask, tgt_x, tgt_y]
        ]
        logits = model(lid, ctx_x, ctx_y, pmask, tgt_x)  # (N, 1000)

        # NLL loss: bin target to bucket index, minimize -log p(bin)
        bin_idx = (tgt_y * N_BINS).long().clamp(0, N_BINS - 1)
        loss = F.cross_entropy(logits, bin_idx)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        total_loss += loss.item(); n_batch += 1

    sch.step()
    avg_loss = total_loss / n_batch

    if (epoch + 1) % 5 == 0 or epoch == 0:
        cal_med, cal_mean = eval_nll(model, cal_dl)
        marker = ""
        if cal_med < best_nll:
            best_nll = cal_med
            best_st = {k: v.clone() for k, v in model.state_dict().items()}
            no_imp = 0; marker = "  *"
        else:
            no_imp += 1
        print(f"  ep {epoch+1:3d}: train_loss={avg_loss:.4f}  cal_NLL={cal_med:.4f}{marker}")
        if no_imp >= 5:
            print(f"  Early stop"); break

if best_st is not None:
    model.load_state_dict(best_st)

print(f"\nFinal evaluation:")
cal_med, cal_mean = eval_nll(model, cal_dl)
te_med, te_mean = eval_nll(model, test_dl)
print(f"  Cal  NLL: median={cal_med:.4f}  mean={cal_mean:.4f}")
print(f"  Test NLL: median={te_med:.4f}   mean={te_mean:.4f}")
print(f"  EXP-016 local: 3.814  Kaggle: 3.837")

torch.save({
    "state": best_st,
    "n_params": n_params,
}, "experiments/exp022_model.pt")
print(f"\nSaved: experiments/exp022_model.pt")
print(f"Total time: {time.time() - t0:.1f}s")
