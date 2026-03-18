"""EXP-010: Best of both — v2 architecture with Gaussian NLL loss + sigma warmup."""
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

rng = np.random.default_rng(42)
train_idx, cal_idx, test_idx = [], [], []
for lid in range(12):
    mask = np.where(learner == lid)[0]
    perm = rng.permutation(mask)
    n = len(perm); nt = int(n * 0.15)
    test_idx.extend(perm[:nt])
    cal_idx.extend(perm[nt:2*nt])
    train_idx.extend(perm[2*nt:])
train_idx, cal_idx, test_idx = map(np.array, [train_idx, cal_idx, test_idx])
print(f"Split: train={len(train_idx)} cal={len(cal_idx)} test={len(test_idx)}")

SEQ_LEN = 40


def build_examples(curve_indices, multi_truncate=True):
    inputs, metas, targets = [], [], []
    for ci in curve_indices:
        curve = data[ci]
        valid = np.where(~np.isnan(curve))[0]
        if len(valid) < 17: continue
        lid = learner[ci]
        if multi_truncate:
            min_start = max(10, len(valid) - 40)
            for end_pos in range(min_start, len(valid) - 16 + 1):
                kept = valid[:end_pos]
                ti = kept[-1] + 16
                if ti >= 137 or np.isnan(curve[ti]): continue
                vals = curve[kept]
                seq = vals[-SEQ_LEN:] if len(vals) >= SEQ_LEN else np.pad(vals, (SEQ_LEN-len(vals), 0), mode="edge")
                inputs.append(seq); metas.append([lid, len(kept), kept[-1]]); targets.append(curve[ti])
        else:
            kept = valid[:-16]
            ti = kept[-1] + 16
            if ti >= 137 or np.isnan(curve[ti]): continue
            vals = curve[kept]
            seq = vals[-SEQ_LEN:] if len(vals) >= SEQ_LEN else np.pad(vals, (SEQ_LEN-len(vals), 0), mode="edge")
            inputs.append(seq); metas.append([lid, len(kept), kept[-1]]); targets.append(curve[ti])
    return (np.array(inputs, dtype=np.float32),
            np.array(metas, dtype=np.float32),
            np.array(targets, dtype=np.float32))


print("Building datasets...")
train_inp, train_meta, train_tgt = build_examples(train_idx, multi_truncate=True)
cal_inp, cal_meta, cal_tgt = build_examples(cal_idx, multi_truncate=False)
test_inp, test_meta, test_tgt = build_examples(test_idx, multi_truncate=False)
print(f"  Train: {len(train_tgt)}, Cal: {len(cal_tgt)}, Test: {len(test_tgt)}")


class CurveNetV3(nn.Module):
    def __init__(self, seq_len=40, n_learners=12, emb_dim=8):
        super().__init__()
        self.learner_emb = nn.Embedding(n_learners, emb_dim)
        self.conv = nn.Sequential(
            nn.Conv1d(1, 48, 5, padding=2), nn.ReLU(), nn.BatchNorm1d(48),
            nn.Conv1d(48, 48, 5, padding=2), nn.ReLU(), nn.BatchNorm1d(48),
            nn.Conv1d(48, 48, 5, padding=2), nn.ReLU(), nn.BatchNorm1d(48),
            nn.AdaptiveAvgPool1d(8),
        )
        head_in = 48 * 8 + emb_dim + 2
        self.loc_head = nn.Sequential(
            nn.Linear(head_in, 128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1),
        )
        self.sig_head = nn.Sequential(
            nn.Linear(head_in, 64), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(64, 1),
        )
        # Init sigma bias to log(0.02)
        self.sig_head[-1].bias.data.fill_(math.log(0.02))

    def forward(self, seq, lid, meta):
        x = self.conv(seq.unsqueeze(1)).flatten(1)
        emb = self.learner_emb(lid)
        feat = torch.cat([x, emb, meta[:, 1:2]/100, meta[:, 2:3]/100], 1)
        loc = self.loc_head(feat).squeeze(1)
        log_sig = self.sig_head(feat).squeeze(1)
        return loc, log_sig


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

model = CurveNetV3().to(DEVICE)
print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

# Phase 1: MSE warmup (10 epochs) — stable point prediction learning
# Phase 2: Gaussian NLL (50 epochs) — learn sigma
BATCH = 2048
N_TRAIN = len(train_tgt_t)
best_cal_nll = 999
best_state = None


def gaussian_nll(loc, log_sigma, target, sigma_min=0.008, sigma_max=0.15):
    sigma = torch.exp(log_sigma).clamp(min=sigma_min, max=sigma_max)
    nll = log_sigma + 0.5 * ((target - loc) / sigma) ** 2
    # Clip individual NLLs to prevent extreme gradients
    return nll.clamp(max=10.0).mean()


# Phase 1: MSE warmup
print("\n--- Phase 1: MSE warmup ---")
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
for epoch in range(10):
    model.train()
    perm = torch.randperm(N_TRAIN, device=DEVICE)
    eloss = 0; nb = 0
    for s in range(0, N_TRAIN, BATCH):
        idx = perm[s:s+BATCH]
        loc, _ = model(train_inp_t[idx], train_lid_t[idx], train_meta_t[idx])
        loss = nn.functional.mse_loss(loc, train_tgt_t[idx])
        optimizer.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step(); eloss += loss.item(); nb += 1
    model.eval()
    with torch.no_grad():
        t_loc, _ = model(test_inp_t, test_lid_t, test_meta_t)
        mae = torch.abs(t_loc - test_tgt_t).mean().item()
    if epoch % 3 == 0:
        print(f"  ep {epoch}: loss={eloss/nb:.4f} test_MAE={mae:.4f}")

# Phase 2: Gaussian NLL
print("\n--- Phase 2: Gaussian NLL ---")
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-3)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=60)
patience = 12
patience_ctr = 0

for epoch in range(60):
    model.train()
    perm = torch.randperm(N_TRAIN, device=DEVICE)
    eloss = 0; nb = 0
    for s in range(0, N_TRAIN, BATCH):
        idx = perm[s:s+BATCH]
        loc, log_sig = model(train_inp_t[idx], train_lid_t[idx], train_meta_t[idx])
        loss = gaussian_nll(loc, log_sig, train_tgt_t[idx])
        optimizer.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        optimizer.step(); eloss += loss.item(); nb += 1
    scheduler.step()

    # Eval on cal
    model.eval()
    with torch.no_grad():
        c_loc, c_log_sig = model(cal_inp_t, cal_lid_t, cal_meta_t)
        c_sig = torch.exp(c_log_sig).clamp(0.008, 0.15)
        pmfs = truncnorm_pmf_batch(c_loc, c_sig)
        cal_nll, cal_mean, _ = compute_nll(pmfs, cal_tgt_t)
        cal_mae = torch.abs(c_loc - cal_tgt_t).mean().item()

    improved = cal_nll < best_cal_nll
    if improved:
        best_cal_nll = cal_nll
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
        patience_ctr = 0

    if epoch % 5 == 0 or improved:
        print(f"  ep {epoch:2d}: loss={eloss/nb:.3f}  "
              f"cal_NLL={cal_nll:.3f} (mean={cal_mean:.3f})  MAE={cal_mae:.4f}  "
              f"sig=[{c_sig.min().item():.4f},{c_sig.median().item():.4f},{c_sig.max().item():.4f}]"
              f"{'  *' if improved else ''}")

    if not improved:
        patience_ctr += 1
        if patience_ctr >= patience:
            print(f"  Early stopping at epoch {epoch}")
            break

# === Final eval on test ===
model.load_state_dict(best_state)
model.eval()
with torch.no_grad():
    t_loc, t_log_sig = model(test_inp_t, test_lid_t, test_meta_t)
    t_sig = torch.exp(t_log_sig).clamp(0.008, 0.15)
    pmfs = truncnorm_pmf_batch(t_loc, t_sig)
    test_nll, test_mean, _ = compute_nll(pmfs, test_tgt_t)
    test_mae = torch.abs(t_loc - test_tgt_t).mean().item()

print(f"\n=== RESULTS ===")
print(f"Cal NLL: {best_cal_nll:.3f}")
print(f"Test NLL: {test_nll:.3f} (mean={test_mean:.3f}), gap={test_nll-best_cal_nll:+.3f}")
print(f"Test MAE: {test_mae:.4f}")
print(f"Test sigma: [{t_sig.min().item():.4f}, {t_sig.median().item():.4f}, {t_sig.max().item():.4f}]")

# Also test with fixed sigma (in case learned sigma doesn't generalize)
print("\nWith fixed sigma:")
for s in [0.012, 0.013, 0.014, 0.015, 0.018]:
    pmfs = truncnorm_pmf_batch(t_loc, torch.full_like(t_loc, s))
    nll, mn, _ = compute_nll(pmfs, test_tgt_t)
    print(f"  sigma={s:.3f}  NLL={nll:.3f} (mean={mn:.3f})")

# Save
torch.save({"state_dict": best_state, "seq_len": SEQ_LEN}, "experiments/exp010_model.pt")
print(f"\nDone in {time.time() - t0:.1f}s")
