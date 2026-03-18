"""EXP-011: Best point predictor + post-hoc sigma calibration.
Fast GPU version: vectorized data building, no scipy, DataLoader batching.
"""
import sys, io, time, math
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from src.data import load_train, load_eval, get_observed, ANCHORS, N_BINS
from src.fast_knn import truncnorm_pmf_batch, compute_nll, DEVICE
from src.submit import make_submission

t0 = time.time()
data, learner = load_train()

# 3-way stratified split by learner
rng = np.random.default_rng(42)
train_idx, cal_idx, test_idx = [], [], []
for lid in range(12):
    mask = np.where(learner == lid)[0]
    perm = rng.permutation(mask)
    n = len(perm); nt = int(n * 0.15)
    test_idx.extend(perm[:nt])
    cal_idx.extend(perm[nt:2*nt])
    train_idx.extend(perm[2*nt:])
train_idx = np.array(train_idx)
cal_idx   = np.array(cal_idx)
test_idx  = np.array(test_idx)
print(f"Split: train={len(train_idx)} cal={len(cal_idx)} test={len(test_idx)}")

SEQ_LEN = 50
ANCHORS_f = ANCHORS.astype(np.float32)


def build_examples(curve_indices, multi_truncate=True):
    """Fast vectorized dataset builder."""
    seqs, lids, n_obs_arr, last_anchor_arr, targets = [], [], [], [], []
    for ci in curve_indices:
        curve = data[ci]
        valid = np.where(~np.isnan(curve))[0]
        n_valid = len(valid)
        if n_valid < 17:
            continue
        lid = int(learner[ci])
        curve_vals = curve[valid].astype(np.float32)

        if multi_truncate:
            # All truncations from (n_valid-50) to (n_valid-16), step 1
            end_positions = range(max(10, n_valid - 50), n_valid - 16 + 1)
        else:
            end_positions = [n_valid - 16]

        for end_pos in end_positions:
            kept = valid[:end_pos]
            ti = kept[-1] + 16
            if ti >= 137 or np.isnan(curve[ti]):
                continue
            vals = curve_vals[:end_pos]
            n = len(vals)
            if n >= SEQ_LEN:
                seq = vals[-SEQ_LEN:]
            else:
                seq = np.concatenate([np.full(SEQ_LEN - n, vals[0], dtype=np.float32), vals])
            seqs.append(seq)
            lids.append(lid)
            n_obs_arr.append(min(n, 50) / 50.0)
            last_anchor_arr.append(float(ANCHORS_f[kept[-1]]) / 10000.0)
            targets.append(float(curve[ti]))

    seqs   = np.stack(seqs).astype(np.float32)
    meta   = np.column_stack([lids, n_obs_arr, last_anchor_arr]).astype(np.float32)
    tgts   = np.array(targets, dtype=np.float32)
    return seqs, meta, tgts


print("Building datasets...")
t_data = time.time()
tr_s, tr_m, tr_t = build_examples(train_idx, multi_truncate=True)
ca_s, ca_m, ca_t = build_examples(cal_idx,   multi_truncate=False)
te_s, te_m, te_t = build_examples(test_idx,  multi_truncate=False)
print(f"  Train={len(tr_t)}, Cal={len(ca_t)}, Test={len(te_t)} — {time.time()-t_data:.1f}s")


# ── Move everything to GPU once ─────────────────────────────────────────────
def to_gpu(*arrs):
    return [torch.from_numpy(a).to(DEVICE) for a in arrs]

tr_s_g, tr_m_g, tr_t_g = to_gpu(tr_s, tr_m, tr_t)
ca_s_g, ca_m_g, ca_t_g = to_gpu(ca_s, ca_m, ca_t)
te_s_g, te_m_g, te_t_g = to_gpu(te_s, te_m, te_t)

tr_lid_g = tr_m_g[:, 0].long()
ca_lid_g = ca_m_g[:, 0].long()
te_lid_g = te_m_g[:, 0].long()

train_ds = TensorDataset(tr_s_g, tr_lid_g, tr_m_g, tr_t_g)
train_dl = DataLoader(train_ds, batch_size=4096, shuffle=True,
                      drop_last=False, pin_memory=False)


# ── Model ───────────────────────────────────────────────────────────────────
class ResBlock(nn.Module):
    def __init__(self, ch, k=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch),
        )
    def forward(self, x):
        return torch.relu(self.net(x) + x)


class CurveNet(nn.Module):
    def __init__(self, n_learners=12, emb_dim=16, ch=64):
        super().__init__()
        self.emb = nn.Embedding(n_learners, emb_dim)
        self.stem = nn.Sequential(
            nn.Conv1d(1, ch, 5, padding=2), nn.BatchNorm1d(ch), nn.ReLU(),
        )
        self.body = nn.Sequential(
            ResBlock(ch), ResBlock(ch), ResBlock(ch), ResBlock(ch),
        )
        self.pool = nn.AdaptiveAvgPool1d(8)
        head_in = ch * 8 + emb_dim + 2           # +2 for n_obs, last_anchor
        self.head = nn.Sequential(
            nn.Linear(head_in, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.05),
            nn.Linear(128, 1),
        )

    def forward(self, seq, lid, meta):
        x = self.stem(seq.unsqueeze(1))
        x = self.body(x)
        x = self.pool(x).flatten(1)
        feat = torch.cat([x, self.emb(lid), meta[:, 1:]], 1)
        return self.head(feat).squeeze(1)


model = CurveNet().to(DEVICE)
print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")


# ── Training ─────────────────────────────────────────────────────────────────
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=2e-3, epochs=60,
    steps_per_epoch=len(train_dl), pct_start=0.1
)
EPOCHS = 60
best_cal_mae = 999.0
best_state   = None
patience     = 12
no_improve   = 0

print("\n--- Training ---")
for epoch in range(EPOCHS):
    model.train()
    eloss = 0.0; nb = 0
    for seq_b, lid_b, meta_b, tgt_b in train_dl:
        pred = model(seq_b, lid_b, meta_b)
        loss = nn.functional.huber_loss(pred, tgt_b, delta=0.05)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        eloss += loss.item(); nb += 1

    model.eval()
    with torch.no_grad():
        cal_pred  = model(ca_s_g, ca_lid_g, ca_m_g)
        cal_mae   = torch.abs(cal_pred - ca_t_g).mean().item()
        test_pred = model(te_s_g, te_lid_g, te_m_g)
        test_mae  = torch.abs(test_pred - te_t_g).mean().item()

    improved = cal_mae < best_cal_mae
    if improved:
        best_cal_mae = cal_mae
        best_state   = {k: v.clone() for k, v in model.state_dict().items()}
        no_improve   = 0
    else:
        no_improve += 1

    if epoch % 5 == 0 or improved:
        print(f"  ep {epoch:2d}: loss={eloss/nb:.5f}  "
              f"cal_MAE={cal_mae:.4f}  test_MAE={test_mae:.4f}"
              f"{'  *' if improved else ''}")

    if no_improve >= patience:
        print(f"  Early stopping at epoch {epoch}")
        break

# ── Load best checkpoint ──────────────────────────────────────────────────────
model.load_state_dict(best_state)
model.eval()
with torch.no_grad():
    cal_pred  = model(ca_s_g, ca_lid_g, ca_m_g)
    test_pred = model(te_s_g, te_lid_g, te_m_g)

cal_mae  = torch.abs(cal_pred  - ca_t_g).mean().item()
test_mae = torch.abs(test_pred - te_t_g).mean().item()
print(f"\nBest: cal_MAE={cal_mae:.4f}  test_MAE={test_mae:.4f}")


# ── Sigma calibration on cal set ──────────────────────────────────────────────
print("\n--- Global sigma calibration ---")
best_sigma  = 0.015
best_cal_nll = 999.0
for s in [x / 1000.0 for x in range(6, 40)]:
    pmfs = truncnorm_pmf_batch(cal_pred, torch.full_like(cal_pred, s))
    nll, _, _ = compute_nll(pmfs, ca_t_g)
    if nll < best_cal_nll:
        best_cal_nll = nll
        best_sigma   = s
print(f"  Best global sigma={best_sigma:.3f}  cal_NLL={best_cal_nll:.3f}")

# Evaluate on test with best global sigma
pmfs = truncnorm_pmf_batch(test_pred, torch.full_like(test_pred, best_sigma))
test_nll, test_mean, _ = compute_nll(pmfs, te_t_g)
print(f"  Test NLL={test_nll:.3f} (mean={test_mean:.3f})  gap={test_nll-best_cal_nll:+.3f}")


# ── Per-learner sigma calibration ─────────────────────────────────────────────
print("\n--- Per-learner sigma calibration ---")
cal_lids_np  = ca_m[:, 0].astype(int)
test_lids_np = te_m[:, 0].astype(int)
learner_sigma = {}
for lid in range(12):
    idx = torch.where(torch.from_numpy(cal_lids_np == lid).to(DEVICE))[0]
    if len(idx) == 0:
        learner_sigma[lid] = best_sigma; continue
    lp, lt = cal_pred[idx], ca_t_g[idx]
    bs, bn = best_sigma, 999.0
    for s in [x / 1000.0 for x in range(6, 40)]:
        pmfs = truncnorm_pmf_batch(lp, torch.full_like(lp, s))
        nll, _, _ = compute_nll(pmfs, lt)
        if nll < bn:
            bn = nll; bs = s
    learner_sigma[lid] = bs
    print(f"  Learner {lid:2d}: sigma={bs:.3f}")

# Test with per-learner sigma
test_sigma_t = torch.full_like(test_pred, best_sigma)
for lid in range(12):
    idx = torch.where(torch.from_numpy(test_lids_np == lid).to(DEVICE))[0]
    test_sigma_t[idx] = learner_sigma[lid]
pmfs_pl = truncnorm_pmf_batch(test_pred, test_sigma_t)
test_nll_pl, test_mean_pl, _ = compute_nll(pmfs_pl, te_t_g)
print(f"\nPer-learner sigma  → test_NLL={test_nll_pl:.3f} (mean={test_mean_pl:.3f})")


# ── Save best model ────────────────────────────────────────────────────────────
torch.save({
    "state_dict":    best_state,
    "seq_len":       SEQ_LEN,
    "sigma":         best_sigma,
    "learner_sigma": learner_sigma,
}, "experiments/exp011_model.pt")

print(f"\n=== FINAL ===")
print(f"Test MAE:              {test_mae:.4f}")
print(f"Test NLL (global σ):   {test_nll:.3f}   (cal={best_cal_nll:.3f}, gap={test_nll-best_cal_nll:+.3f})")
print(f"Test NLL (per-learner σ): {test_nll_pl:.3f}")
print(f"Total time: {time.time()-t0:.1f}s")
