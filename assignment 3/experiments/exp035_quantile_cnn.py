"""EXP-035: Quantile regression CNN.

Instead of predicting μ + global σ → Gaussian PMF, predict quantiles directly.
This allows asymmetric, non-Gaussian distributions per sample.

Predict 9 quantiles: [0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.80, 0.90, 0.95]
Use pinball loss per quantile. Reconstruct PMF by interpolation.

Uses same CNN architecture as EXP-016 but with multi-output head.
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
from src.fast_knn import compute_nll, DEVICE
from src.submit import make_submission

t0 = time.time()
SEQ_LEN    = 50
ANCHORS_f  = ANCHORS.astype(np.float32)
BATCH_SIZE = 512
N_EPOCHS   = 60
LR         = 3e-4
N_SEEDS    = 3

# Quantile levels
QUANTILES = torch.tensor([0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.80, 0.90, 0.95],
                          device=DEVICE)
N_Q = len(QUANTILES)
BIN_EDGES = torch.linspace(0, 1, N_BINS + 1, device=DEVICE)  # 1001 edges for 1000 bins
BIN_CENTERS = (BIN_EDGES[:-1] + BIN_EDGES[1:]) / 2  # 1000 centers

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
    def __init__(self, indices, multi_truncate=True):
        self.examples = []
        for i in indices:
            curve = data[i]; valid = np.where(~np.isnan(curve))[0]
            if len(valid) < 17: continue
            lid = int(learner[i])
            vals = curve[valid].astype(np.float32)
            if multi_truncate:
                ep_min = max(16, len(valid) - SEQ_LEN)
                ep_max = len(valid) - 16
                step = max(1, (ep_max - ep_min) // 5)
                ep_range = list(range(ep_min, ep_max + 1, step))
                if ep_max not in ep_range: ep_range.append(ep_max)
            else:
                ep_range = [len(valid) - 16]
            for ep in ep_range:
                kept = valid[:ep]; ti = kept[-1] + 16
                if ti >= 137 or np.isnan(curve[ti]): continue
                kv = vals[:ep]
                n = len(kv)
                raw = kv[-SEQ_LEN:] if n >= SEQ_LEN else np.concatenate([np.full(SEQ_LEN-n, kv[0], np.float32), kv])
                meta = np.array([lid, min(n,50)/50.0, float(ANCHORS_f[kept[-1]])/10000.0], np.float32)
                last_val = float(raw[-1])
                target = float(curve[ti])
                self.examples.append((raw, lid, meta, last_val, target))
    def __len__(self): return len(self.examples)
    def __getitem__(self, idx):
        raw, lid, meta, lv, tgt = self.examples[idx]
        return torch.from_numpy(raw), lid, torch.from_numpy(meta), lv, tgt

print("Building datasets...")
train_ds = LCDataset(train_idx, multi_truncate=True)
cal_ds   = LCDataset(cal_idx,   multi_truncate=False)
test_ds  = LCDataset(test_idx,  multi_truncate=False)
print(f"  Train={len(train_ds)}, Cal={len(cal_ds)}, Test={len(test_ds)}")

train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0,
                      pin_memory=(DEVICE.type == "cuda"))
cal_dl   = DataLoader(cal_ds,  batch_size=1024, shuffle=False, num_workers=0)
test_dl  = DataLoader(test_ds, batch_size=1024, shuffle=False, num_workers=0)


class ResBlock(nn.Module):
    def __init__(self, ch, k=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch))
    def forward(self, x): return torch.relu(self.net(x) + x)

class QuantileCNN(nn.Module):
    def __init__(self, n_learners=12, emb_dim=16, ch=64, n_quantiles=N_Q):
        super().__init__()
        self.emb  = nn.Embedding(n_learners, emb_dim)
        self.stem = nn.Sequential(nn.Conv1d(1, ch, 5, padding=2), nn.BatchNorm1d(ch), nn.ReLU())
        self.body = nn.Sequential(ResBlock(ch), ResBlock(ch), ResBlock(ch), ResBlock(ch))
        self.pool = nn.AdaptiveAvgPool1d(8)
        feat_dim = ch * 8 + emb_dim + 2
        self.head = nn.Sequential(
            nn.Linear(feat_dim, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.05),
            nn.Linear(128, n_quantiles))  # output N_Q quantile values

    def forward(self, seq, lid, meta):
        x = self.stem(seq.unsqueeze(1)); x = self.body(x); x = self.pool(x).flatten(1)
        feat = torch.cat([x, self.emb(lid), meta[:,1:]], 1)
        raw_q = self.head(feat)  # (B, N_Q)
        # Enforce monotonicity: cumulative softmax deltas
        # First quantile is sigmoid (absolute), rest are positive deltas
        q0 = torch.sigmoid(raw_q[:, 0:1])  # base quantile in [0,1]
        deltas = F.softplus(raw_q[:, 1:])   # positive increments
        quantiles = torch.cat([q0, q0 + torch.cumsum(deltas, dim=1)], dim=1)
        return quantiles.clamp(0, 1)


def pinball_loss(pred_q, target, quantile_levels):
    """Pinball (quantile) loss. pred_q: (B, N_Q), target: (B,)"""
    errors = target.unsqueeze(1) - pred_q  # (B, N_Q)
    loss = torch.where(errors >= 0,
                       quantile_levels * errors,
                       (quantile_levels - 1) * errors)
    return loss.mean()


def quantiles_to_pmf(quantiles, n_bins=N_BINS):
    """Convert quantile predictions to PMF over bins.
    quantiles: (B, N_Q) — predicted values at QUANTILES levels
    Returns: (B, n_bins) PMF
    """
    B = quantiles.shape[0]
    # Build piecewise-linear CDF from quantiles
    # Add boundary points: (value=0, cdf=0) and (value=1, cdf=1)
    q_levels = torch.cat([torch.zeros(1, device=quantiles.device),
                          QUANTILES,
                          torch.ones(1, device=quantiles.device)])  # (N_Q+2,)
    q_values = torch.cat([torch.zeros(B, 1, device=quantiles.device),
                          quantiles,
                          torch.ones(B, 1, device=quantiles.device)], dim=1)  # (B, N_Q+2)

    # Evaluate CDF at each bin edge via linear interpolation
    # bin_edges: (n_bins+1,)
    # For each bin edge, find where it falls in q_values and interpolate q_levels
    edges = BIN_EDGES.unsqueeze(0).expand(B, -1)  # (B, n_bins+1)

    # Searchsorted to find position of each edge in q_values
    # q_values is sorted (monotone enforced)
    idx = torch.searchsorted(q_values, edges)  # (B, n_bins+1)
    idx = idx.clamp(1, q_values.shape[1] - 1)

    # Linear interpolation
    lower_val = torch.gather(q_values, 1, idx - 1)
    upper_val = torch.gather(q_values, 1, idx)
    lower_cdf = q_levels[idx - 1]  # broadcast
    upper_cdf = q_levels[idx]

    denom = (upper_val - lower_val).clamp(min=1e-8)
    frac = ((edges - lower_val) / denom).clamp(0, 1)
    cdf_at_edges = lower_cdf + frac * (upper_cdf - lower_cdf)  # (B, n_bins+1)

    # PMF = diff of CDF
    pmf = cdf_at_edges[:, 1:] - cdf_at_edges[:, :-1]  # (B, n_bins)
    pmf = pmf.clamp(min=1e-10)
    pmf = pmf / pmf.sum(dim=1, keepdim=True)
    return pmf


def eval_model(model, dl):
    model.eval()
    all_pmfs, all_tgt, all_mae = [], [], []
    with torch.no_grad():
        for seq, lid, meta, lv, tgt in dl:
            seq, meta = seq.to(DEVICE), meta.to(DEVICE)
            lid_t = meta[:,0].long()
            tgt_t = torch.tensor(tgt, dtype=torch.float32, device=DEVICE)
            quantiles = model(seq, lid_t, meta)
            # Median (index 4 = 0.50 quantile) for MAE
            median_pred = quantiles[:, 4]
            all_mae.append((median_pred - tgt_t).abs())
            pmfs = quantiles_to_pmf(quantiles)
            all_pmfs.append(pmfs)
            all_tgt.append(tgt_t)
    mae = torch.cat(all_mae).mean().item()
    pmfs = torch.cat(all_pmfs)
    tgts = torch.cat(all_tgt)
    med_nll, mean_nll, _ = compute_nll(pmfs, tgts)
    return pmfs, tgts, mae, med_nll


def train_one(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    model = QuantileCNN().to(DEVICE)
    if seed == 0:
        print(f"  Params: {sum(p.numel() for p in model.parameters()):,}")

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=N_EPOCHS)
    scaler = torch.amp.GradScaler(enabled=True)

    best_nll = 999; best_st = None; no_imp = 0
    for epoch in range(N_EPOCHS):
        model.train()
        total_loss = 0; n_batch = 0
        for seq, lid, meta, lv, tgt in train_dl:
            seq, meta = seq.to(DEVICE), meta.to(DEVICE)
            lid_t = meta[:,0].long()
            tgt_t = torch.tensor(tgt, dtype=torch.float32, device=DEVICE)
            with torch.amp.autocast("cuda"):
                quantiles = model(seq, lid_t, meta)
                loss = pinball_loss(quantiles, tgt_t, QUANTILES)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            total_loss += loss.item(); n_batch += 1
        sch.step()

        if (epoch + 1) % 5 == 0 or epoch == 0:
            _, _, cal_mae, cal_nll = eval_model(model, cal_dl)
            marker = ""
            if cal_nll < best_nll:
                best_nll = cal_nll
                best_st = {k: v.clone() for k, v in model.state_dict().items()}
                no_imp = 0; marker = " *"
            else:
                no_imp += 1
            print(f"    ep {epoch+1:3d}: loss={total_loss/n_batch:.6f}  "
                  f"cal_MAE={cal_mae:.5f}  cal_NLL={cal_nll:.4f}{marker}")
            if no_imp >= 5:
                print("    Early stop"); break

    model.load_state_dict(best_st)
    return model


print(f"\n--- Training {N_SEEDS} quantile CNNs ---")
models = []
for seed in range(N_SEEDS):
    print(f"\nSeed {seed}:")
    m = train_one(seed)
    _, _, test_mae, test_nll = eval_model(m, test_dl)
    print(f"  test_MAE={test_mae:.5f}  test_NLL={test_nll:.4f}")
    models.append(m)

# ── Ensemble ──
print("\n--- Ensemble evaluation ---")
for m in models: m.eval()
all_pmfs, all_tgt = [], []
with torch.no_grad():
    for seq, lid, meta, lv, tgt in test_dl:
        seq, meta = seq.to(DEVICE), meta.to(DEVICE)
        lid_t = meta[:,0].long()
        tgt_t = torch.tensor(tgt, dtype=torch.float32, device=DEVICE)
        pmf_sum = None
        for m in models:
            q = m(seq, lid_t, meta)
            pmfs = quantiles_to_pmf(q)
            if pmf_sum is None: pmf_sum = pmfs
            else: pmf_sum = pmf_sum + pmfs
        pmf_avg = pmf_sum / len(models)
        pmf_avg = pmf_avg / pmf_avg.sum(dim=1, keepdim=True)
        all_pmfs.append(pmf_avg)
        all_tgt.append(tgt_t)

all_pmfs = torch.cat(all_pmfs)
all_tgt = torch.cat(all_tgt)
ens_med, ens_mean, _ = compute_nll(all_pmfs, all_tgt)
print(f"Ensemble test NLL: med={ens_med:.4f}  mean={ens_mean:.4f}")
print(f"EXP-016 reference: med=3.8139")

# ── Save + submission ──
torch.save({"states": [m.state_dict() for m in models]}, "experiments/exp035_model.pt")

print("\nGenerating submission...")
eval_data, eval_learner = load_eval()
eval_seqs, eval_metas = [], []
for i, curve in enumerate(eval_data):
    obs_idx, obs_vals = get_observed(curve)
    lid = int(eval_learner[i]); vals = obs_vals.astype(np.float32); n = len(vals)
    raw = vals[-SEQ_LEN:] if n >= SEQ_LEN else np.concatenate([np.full(SEQ_LEN-n, vals[0], np.float32), vals])
    eval_seqs.append(raw)
    eval_metas.append([lid, min(n,50)/50.0, float(ANCHORS_f[obs_idx[-1]])/10000.0])

eval_seqs_t = torch.from_numpy(np.stack(eval_seqs)).to(DEVICE)
eval_meta_t = torch.from_numpy(np.array(eval_metas, np.float32)).to(DEVICE)
eval_lid_t = eval_meta_t[:,0].long()

with torch.no_grad():
    pmf_sum = None
    for m in models:
        q = m(eval_seqs_t, eval_lid_t, eval_meta_t)
        pmfs = quantiles_to_pmf(q)
        if pmf_sum is None: pmf_sum = pmfs
        else: pmf_sum = pmf_sum + pmfs
    pmf_avg = pmf_sum / len(models)
    pmf_avg = pmf_avg / pmf_avg.sum(dim=1, keepdim=True)

make_submission(pmf_avg.cpu().numpy(), "submissions/exp035_quantile_cnn.csv")
print(f"\nTotal time: {time.time()-t0:.0f}s")
