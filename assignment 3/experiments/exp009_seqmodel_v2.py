"""EXP-009: Improved sequence model — bigger, more stable, better sigma handling."""
import sys, io, time, math
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from src.data import load_train, load_eval, get_observed, ANCHORS, N_BINS
from src.fast_knn import truncnorm_pmf_batch, compute_nll, DEVICE
from src.submit import make_submission
from scipy.optimize import curve_fit

t0 = time.time()
data, learner = load_train()

# === Split: 85% train, 15% test (no cal — use cross-val instead) ===
rng = np.random.default_rng(42)
train_idx, test_idx = [], []
for lid in range(12):
    mask = np.where(learner == lid)[0]
    perm = rng.permutation(mask)
    nt = int(len(perm) * 0.15)
    test_idx.extend(perm[:nt])
    train_idx.extend(perm[nt:])
train_idx, test_idx = np.array(train_idx), np.array(test_idx)
print(f"Split: train={len(train_idx)} test={len(test_idx)}")

SEQ_LEN = 50


def simulate_eval(curve):
    valid = np.where(~np.isnan(curve))[0]
    if len(valid) < 17:
        return None
    kept = valid[:-16]
    ti = kept[-1] + 16
    if ti >= 137 or np.isnan(curve[ti]):
        return None
    return kept, curve[kept], ti, curve[ti]


def build_examples(curve_indices, multi_truncate=True):
    inputs, metas, targets = [], [], []
    for ci in curve_indices:
        curve = data[ci]
        valid = np.where(~np.isnan(curve))[0]
        if len(valid) < 17:
            continue
        lid = learner[ci]

        if multi_truncate:
            # Multiple truncations per curve
            min_start = max(10, len(valid) - 50)
            for end_pos in range(min_start, len(valid) - 16 + 1):
                kept = valid[:end_pos]
                ti = kept[-1] + 16
                if ti >= 137 or np.isnan(curve[ti]):
                    continue
                vals = curve[kept]
                if len(vals) >= SEQ_LEN:
                    seq = vals[-SEQ_LEN:]
                else:
                    seq = np.pad(vals, (SEQ_LEN - len(vals), 0), mode="edge")
                inputs.append(seq)
                metas.append([lid, len(kept), kept[-1]])
                targets.append(curve[ti])
        else:
            kept = valid[:-16]
            ti = kept[-1] + 16
            if ti >= 137 or np.isnan(curve[ti]):
                continue
            vals = curve[kept]
            if len(vals) >= SEQ_LEN:
                seq = vals[-SEQ_LEN:]
            else:
                seq = np.pad(vals, (SEQ_LEN - len(vals), 0), mode="edge")
            inputs.append(seq)
            metas.append([lid, len(kept), kept[-1]])
            targets.append(curve[ti])

    return (np.array(inputs, dtype=np.float32),
            np.array(metas, dtype=np.float32),
            np.array(targets, dtype=np.float32))


print("Building datasets...")
train_inp, train_meta, train_tgt = build_examples(train_idx, multi_truncate=True)
test_inp, test_meta, test_tgt = build_examples(test_idx, multi_truncate=False)
print(f"  Train: {len(train_tgt)}, Test: {len(test_tgt)}")


# === Model: deeper CNN with residual connections ===
class ResBlock(nn.Module):
    def __init__(self, channels, kernel_size=5):
        super().__init__()
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=kernel_size // 2)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=kernel_size // 2)
        self.norm1 = nn.BatchNorm1d(channels)
        self.norm2 = nn.BatchNorm1d(channels)

    def forward(self, x):
        residual = x
        x = torch.relu(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        return torch.relu(x + residual)


class CurveNetV2(nn.Module):
    def __init__(self, seq_len=50, n_learners=12, emb_dim=16, channels=64):
        super().__init__()
        self.learner_emb = nn.Embedding(n_learners, emb_dim)
        self.input_conv = nn.Sequential(
            nn.Conv1d(1, channels, 5, padding=2),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
        )
        self.res_blocks = nn.Sequential(
            ResBlock(channels),
            ResBlock(channels),
            ResBlock(channels),
        )
        self.pool = nn.AdaptiveAvgPool1d(8)  # → (B, channels, 8)

        head_in = channels * 8 + emb_dim + 2
        self.head = nn.Sequential(
            nn.Linear(head_in, 256),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(128, 1),  # predict target value only
        )

    def forward(self, seq, learner_ids, meta):
        x = seq.unsqueeze(1)  # (B, 1, SEQ_LEN)
        x = self.input_conv(x)
        x = self.res_blocks(x)
        x = self.pool(x).flatten(1)
        emb = self.learner_emb(learner_ids)
        combined = torch.cat([x, emb, meta[:, 1:2] / 100, meta[:, 2:3] / 100], dim=1)
        return self.head(combined).squeeze(1)


# === Training with MSE loss (stable, then evaluate with fixed sigma) ===
train_inp_t = torch.from_numpy(train_inp).to(DEVICE)
train_meta_t = torch.from_numpy(train_meta).to(DEVICE)
train_lid_t = train_meta_t[:, 0].long()
train_tgt_t = torch.from_numpy(train_tgt).to(DEVICE)

test_inp_t = torch.from_numpy(test_inp).to(DEVICE)
test_meta_t = torch.from_numpy(test_meta).to(DEVICE)
test_lid_t = test_meta_t[:, 0].long()
test_tgt_t = torch.from_numpy(test_tgt).to(DEVICE)

model = CurveNetV2().to(DEVICE)
print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=60)

BATCH = 4096
N_TRAIN = len(train_tgt_t)
best_test_mae = 999
best_state = None
patience = 10
patience_ctr = 0

for epoch in range(60):
    model.train()
    perm = torch.randperm(N_TRAIN, device=DEVICE)
    epoch_loss = 0
    n_b = 0

    for start in range(0, N_TRAIN, BATCH):
        idx = perm[start:start + BATCH]
        pred = model(train_inp_t[idx], train_lid_t[idx], train_meta_t[idx])
        loss = nn.functional.mse_loss(pred, train_tgt_t[idx])
        # Also add Huber loss for robustness
        loss = loss + 0.5 * nn.functional.smooth_l1_loss(pred, train_tgt_t[idx])

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        epoch_loss += loss.item()
        n_b += 1

    scheduler.step()

    # Eval on test
    model.eval()
    with torch.no_grad():
        test_pred = model(test_inp_t, test_lid_t, test_meta_t)
        test_mae = torch.abs(test_pred - test_tgt_t).mean().item()
        test_median_ae = torch.abs(test_pred - test_tgt_t).median().item()

    improved = test_mae < best_test_mae
    if improved:
        best_test_mae = test_mae
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
        patience_ctr = 0

    if epoch % 5 == 0 or improved:
        # Quick NLL check
        with torch.no_grad():
            pmfs = truncnorm_pmf_batch(test_pred, torch.full_like(test_pred, 0.015))
            nll, _, _ = compute_nll(pmfs, test_tgt_t)
        print(f"  ep {epoch:2d}: loss={epoch_loss/n_b:.4f}  "
              f"MAE={test_mae:.4f}  medAE={test_median_ae:.4f}  "
              f"NLL@0.015={nll:.3f}"
              f"{'  *' if improved else ''}")

    if not improved:
        patience_ctr += 1
        if patience_ctr >= patience:
            print(f"  Early stopping at epoch {epoch}")
            break

# === Final eval ===
model.load_state_dict(best_state)
model.eval()
with torch.no_grad():
    test_pred = model(test_inp_t, test_lid_t, test_meta_t)

test_mae = torch.abs(test_pred - test_tgt_t).mean().item()
print(f"\n=== RESULTS ===")
print(f"Best test MAE: {test_mae:.4f}")

for s in [0.010, 0.012, 0.013, 0.014, 0.015, 0.018, 0.020]:
    pmfs = truncnorm_pmf_batch(test_pred, torch.full_like(test_pred, s))
    nll, mean_nll, _ = compute_nll(pmfs, test_tgt_t)
    print(f"  sigma={s:.3f}  NLL={nll:.3f} (mean={mean_nll:.3f})")

# === Also build baseline for comparison ===
def pow2_func(x, a, b, c):
    return a * x ** (-b) + c

base_preds = []
for i in test_idx:
    task = simulate_eval(data[i])
    if task is None:
        continue
    oi, ov, ti, tv = task
    xo, xp = ANCHORS[oi].astype(float), float(ANCHORS[ti])
    try:
        po, _ = curve_fit(pow2_func, xo, ov, p0=[1, 0.5, np.clip(ov[-1], -0.09, 1.09)],
                          bounds=([0, 0, -0.1], [100, 5, 1.1]), maxfev=5000)
        yp = np.clip(pow2_func(xp, *po), 0, 1)
    except:
        yp = ov[-1]
    n = min(10, len(oi))
    c = np.polyfit(np.log(ANCHORS[oi[-n:]].astype(float)), ov[-n:], 1)
    yl = np.clip(np.polyval(c, np.log(xp)), 0, 1)
    base_preds.append(0.5 * yp + 0.5 * yl)
base_t = torch.tensor(base_preds, dtype=torch.float32, device=DEVICE)
print(f"\nBaseline MAE: {torch.abs(base_t - test_tgt_t).mean().item():.4f}")

# Ensemble
for w in [0.5, 0.6, 0.7, 0.8, 1.0]:
    ens = w * test_pred + (1 - w) * base_t
    mae = torch.abs(ens - test_tgt_t).mean().item()
    for s in [0.012, 0.015]:
        pmfs = truncnorm_pmf_batch(ens, torch.full_like(ens, s))
        nll, _, _ = compute_nll(pmfs, test_tgt_t)
        print(f"  w_nn={w:.1f} s={s:.3f}  MAE={mae:.4f}  NLL={nll:.3f}")

# Save
torch.save({"state_dict": best_state, "seq_len": SEQ_LEN}, "experiments/exp009_model.pt")
print(f"\nDone in {time.time() - t0:.1f}s")
