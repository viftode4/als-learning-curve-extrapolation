"""EXP-008: Sequence model — feed curve values into a network, output distribution."""
import sys, io, time, math
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import curve_fit
from src.data import load_train, load_eval, get_observed, ANCHORS, N_BINS
from src.fast_knn import truncnorm_pmf_batch, compute_nll, DEVICE

t0 = time.time()

# === Build massive training dataset ===
# For each training curve, create many (prefix → target) examples
# at different truncation points, mimicking the eval task

data, learner = load_train()

# 3-way split
rng = np.random.default_rng(42)
split = {"train": [], "cal": [], "test": []}
for lid in range(12):
    mask = np.where(learner == lid)[0]
    perm = rng.permutation(mask)
    n = len(perm)
    nt = int(n * 0.15)
    split["test"].extend(perm[:nt])
    split["cal"].extend(perm[nt:2 * nt])
    split["train"].extend(perm[2 * nt:])
for k in split:
    split[k] = np.array(split[k])
print(f"Curve splits: train={len(split['train'])} cal={len(split['cal'])} test={len(split['test'])}")


SEQ_LEN = 40  # use last 40 observed values as input


def build_examples(curve_indices, multi_truncate=True):
    """Build training examples. Each example:
    - input: last SEQ_LEN values (right-padded with last value if shorter)
    - metadata: [learner_id, curve_length, last_anchor_idx]
    - target: error rate 16 anchors ahead
    """
    inputs, metas, targets = [], [], []
    for ci in curve_indices:
        curve = data[ci]
        valid = np.where(~np.isnan(curve))[0]
        if len(valid) < 17:
            continue
        lid = learner[ci]

        if multi_truncate:
            # Create examples at multiple truncation points
            # Min prefix: 10 points, max: len(valid)-16
            for end_pos in range(max(10, len(valid) - 40), len(valid) - 16 + 1):
                kept = valid[:end_pos]
                target_idx = kept[-1] + 16
                if target_idx >= 137 or np.isnan(curve[target_idx]):
                    continue
                target_val = curve[target_idx]

                # Last SEQ_LEN values
                vals = curve[kept]
                if len(vals) >= SEQ_LEN:
                    seq = vals[-SEQ_LEN:]
                else:
                    seq = np.pad(vals, (SEQ_LEN - len(vals), 0), mode="edge")

                inputs.append(seq)
                metas.append([lid, len(kept), kept[-1]])
                targets.append(target_val)
        else:
            # Single truncation (like eval): remove last 16 observed
            kept = valid[:-16]
            target_idx = kept[-1] + 16
            if target_idx >= 137 or np.isnan(curve[target_idx]):
                continue
            target_val = curve[target_idx]
            vals = curve[kept]
            if len(vals) >= SEQ_LEN:
                seq = vals[-SEQ_LEN:]
            else:
                seq = np.pad(vals, (SEQ_LEN - len(vals), 0), mode="edge")
            inputs.append(seq)
            metas.append([lid, len(kept), kept[-1]])
            targets.append(target_val)

    return (np.array(inputs, dtype=np.float32),
            np.array(metas, dtype=np.float32),
            np.array(targets, dtype=np.float32))


print("Building training examples (multi-truncate)...")
train_inp, train_meta, train_tgt = build_examples(split["train"], multi_truncate=True)
print(f"  Train: {len(train_tgt)} examples")

print("Building cal/test examples (single truncate)...")
cal_inp, cal_meta, cal_tgt = build_examples(split["cal"], multi_truncate=False)
test_inp, test_meta, test_tgt = build_examples(split["test"], multi_truncate=False)
print(f"  Cal: {len(cal_tgt)}, Test: {len(test_tgt)}")


# === Model ===
class CurveNet(nn.Module):
    """1D CNN + MLP on curve sequence → (loc, log_sigma)."""
    def __init__(self, seq_len=40, n_learners=12, emb_dim=8):
        super().__init__()
        self.learner_emb = nn.Embedding(n_learners, emb_dim)

        # 1D CNN on the curve values
        self.conv = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(32, 32, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(8),  # → (B, 32, 8) = 256
        )

        # MLP head
        # Input: conv features (256) + emb (8) + meta (2: curve_len, last_anchor)
        self.head = nn.Sequential(
            nn.Linear(256 + emb_dim + 2, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(64, 2),  # (loc, log_sigma)
        )
        # Initialize log_sigma bias to log(0.02)
        self.head[-1].bias.data[1] = math.log(0.02)

    def forward(self, seq, learner_ids, meta):
        # seq: (B, SEQ_LEN), learner_ids: (B,), meta: (B, 3)
        x = seq.unsqueeze(1)  # (B, 1, SEQ_LEN)
        conv_feat = self.conv(x).flatten(1)  # (B, 256)
        emb = self.learner_emb(learner_ids)  # (B, emb_dim)
        # Normalize meta features
        curve_len = meta[:, 1:2] / 100.0
        last_anchor = meta[:, 2:3] / 100.0
        combined = torch.cat([conv_feat, emb, curve_len, last_anchor], dim=1)
        out = self.head(combined)
        loc = out[:, 0]
        log_sigma = out[:, 1]
        return loc, log_sigma


# === Training ===
# Move to GPU
train_inp_t = torch.from_numpy(train_inp).to(DEVICE)
train_meta_t = torch.from_numpy(train_meta).to(DEVICE)
train_lid_t = train_meta_t[:, 0].long()
train_tgt_t = torch.from_numpy(train_tgt).to(DEVICE)

cal_inp_t = torch.from_numpy(cal_inp).to(DEVICE)
cal_meta_t = torch.from_numpy(cal_meta).to(DEVICE)
cal_lid_t = cal_meta_t[:, 0].long()
cal_tgt_t = torch.from_numpy(cal_tgt).to(DEVICE)

test_inp_t = torch.from_numpy(test_inp).to(DEVICE)
test_meta_t = torch.from_numpy(test_meta).to(DEVICE)
test_lid_t = test_meta_t[:, 0].long()
test_tgt_t = torch.from_numpy(test_tgt).to(DEVICE)

model = CurveNet().to(DEVICE)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=100)

BATCH = 2048
N_TRAIN = len(train_tgt_t)

print(f"\nModel params: {sum(p.numel() for p in model.parameters()):,}")
print(f"Training on {N_TRAIN} examples...")


def gaussian_nll_loss(loc, log_sigma, target):
    """Gaussian NLL: 0.5 * log(2*pi*sigma^2) + 0.5 * ((target - loc) / sigma)^2"""
    sigma = torch.exp(log_sigma).clamp(min=0.005, max=0.3)
    return (log_sigma + 0.5 * ((target - loc) / sigma) ** 2).mean()


def eval_binned_nll(model, inp, lid, meta, targets):
    """Evaluate using the actual Kaggle metric (binned NLL)."""
    model.eval()
    with torch.no_grad():
        loc, log_sig = model(inp, lid, meta)
        sigma = torch.exp(log_sig).clamp(min=0.005, max=0.3)
        pmfs = truncnorm_pmf_batch(loc, sigma)
        med_nll, mean_nll, _ = compute_nll(pmfs, targets)
    return med_nll, mean_nll, loc, sigma


best_cal_nll = 999
best_state = None
patience = 15
patience_ctr = 0

for epoch in range(100):
    model.train()
    perm = torch.randperm(N_TRAIN, device=DEVICE)
    epoch_loss = 0
    n_batches = 0

    for start in range(0, N_TRAIN, BATCH):
        idx = perm[start:start + BATCH]
        loc, log_sig = model(train_inp_t[idx], train_lid_t[idx], train_meta_t[idx])
        loss = gaussian_nll_loss(loc, log_sig, train_tgt_t[idx])

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        epoch_loss += loss.item()
        n_batches += 1

    scheduler.step()

    # Eval on cal (binned NLL = actual metric)
    cal_med, cal_mean, cal_loc, cal_sig = eval_binned_nll(
        model, cal_inp_t, cal_lid_t, cal_meta_t, cal_tgt_t)

    improved = cal_med < best_cal_nll
    if improved:
        best_cal_nll = cal_med
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
        patience_ctr = 0

    if epoch % 10 == 0 or improved:
        cal_mae = torch.abs(cal_loc - cal_tgt_t).mean().item()
        print(f"  ep {epoch:3d}: loss={epoch_loss/n_batches:.3f}  "
              f"cal_NLL={cal_med:.3f} (mean={cal_mean:.3f})  "
              f"cal_MAE={cal_mae:.4f}  "
              f"sigma=[{cal_sig.min().item():.4f},{cal_sig.median().item():.4f},{cal_sig.max().item():.4f}]"
              f"{'  *' if improved else ''}")

    if not improved:
        patience_ctr += 1
        if patience_ctr >= patience:
            print(f"  Early stopping at epoch {epoch}")
            break

# === Final evaluation ===
model.load_state_dict(best_state)
test_med, test_mean, test_loc, test_sig = eval_binned_nll(
    model, test_inp_t, test_lid_t, test_meta_t, test_tgt_t)
test_mae = torch.abs(test_loc - test_tgt_t).mean().item()

print(f"\n=== RESULTS ===")
print(f"Best cal NLL: {best_cal_nll:.3f}")
print(f"Test NLL: {test_med:.3f} (mean={test_mean:.3f})")
print(f"Test MAE: {test_mae:.4f}")
print(f"Test sigma: [{test_sig.min().item():.4f}, {test_sig.median().item():.4f}, {test_sig.max().item():.4f}]")

# Baseline comparison
from src.fast_knn import truncnorm_pmf_batch as tpb
pow2_preds = []
for i in split["test"]:
    valid = np.where(~np.isnan(data[i]))[0]
    if len(valid) < 17:
        continue
    kept = valid[:-16]
    target_idx = kept[-1] + 16
    if target_idx >= 137 or np.isnan(data[i][target_idx]):
        continue
    obs_vals = data[i][kept]
    x_obs = ANCHORS[kept].astype(float)
    x_pred = float(ANCHORS[target_idx])
    try:
        def pf(x, a, b, c): return a * x**(-b) + c
        popt, _ = curve_fit(pf, x_obs, obs_vals, p0=[1, 0.5, obs_vals[-1]],
                            bounds=([0,0,-0.1],[100,5,1.1]), maxfev=5000)
        y_pow2 = np.clip(pf(x_pred, *popt), 0, 1)
    except:
        y_pow2 = obs_vals[-1]
    n = min(10, len(kept))
    xl = np.log(ANCHORS[kept[-n:]].astype(float))
    yl = obs_vals[-n:]
    c = np.polyfit(xl, yl, 1)
    y_lin = np.clip(np.polyval(c, np.log(x_pred)), 0, 1)
    pow2_preds.append(0.5 * y_pow2 + 0.5 * y_lin)

base_t = torch.tensor(pow2_preds, dtype=torch.float32, device=DEVICE)
pmfs = tpb(base_t, torch.full_like(base_t, 0.020))
bm, bn, _ = compute_nll(pmfs, test_tgt_t)
print(f"\nBaseline (pow2+lin s=0.020): test NLL={bm:.3f} (mean={bn:.3f})")

# Save
torch.save({"state_dict": best_state, "seq_len": SEQ_LEN}, "experiments/exp008_model.pt")
print(f"\nDone in {time.time() - t0:.1f}s")
