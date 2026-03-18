"""EXP-037: 10-seed CNN ensemble with AMP.

Same architecture as EXP-016 (delta prediction, ResNet CNN).
Going 3→10 models reduces ensemble variance by ~√(10/3) ≈ 1.8x.
AMP for faster training on 6GB GPU.
"""
import sys, time, math
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from src.data import load_train, load_eval, get_observed, ANCHORS, N_BINS
from src.fast_knn import truncnorm_pmf_batch, compute_nll, DEVICE
from src.submit import make_submission
from pathlib import Path

t0 = time.time()
SEQ_LEN   = 50
N_ENS     = 10
SEEDS     = [0, 7, 14, 21, 28, 35, 42, 49, 56, 63]
BATCH     = 8192          # 2x bigger batches for speed
MAX_EPOCH = 40            # fewer epochs (early stop handles convergence)
PATIENCE  = 8             # tighter early stopping
ANCHORS_f = ANCHORS.astype(np.float32)
OUT_DIR   = Path(__file__).resolve().parent.parent / "submissions"

data, learner = load_train()

# Same stratified split as exp016
rng = np.random.default_rng(42)
train_idx, cal_idx, test_idx = [], [], []
for lid in range(12):
    mask = np.where(learner == lid)[0]
    perm = rng.permutation(mask)
    n = len(perm); nt = int(n * 0.15)
    test_idx.extend(perm[:nt]); cal_idx.extend(perm[nt:2*nt]); train_idx.extend(perm[2*nt:])
train_idx, cal_idx, test_idx = map(np.array, [train_idx, cal_idx, test_idx])
print(f"Split: train={len(train_idx)} cal={len(cal_idx)} test={len(test_idx)}")


def build_examples(curve_indices, multi_truncate=True):
    """Target = delta = y_true - last_val."""
    seqs, lids, n_obs_a, last_anc_a, last_vals, targets_delta = [], [], [], [], [], []
    for ci in curve_indices:
        curve = data[ci]; valid = np.where(~np.isnan(curve))[0]
        if len(valid) < 17: continue
        lid = int(learner[ci]); vals = curve[valid].astype(np.float32)
        eps = range(max(10, len(valid)-50), len(valid)-16+1) if multi_truncate else [len(valid)-16]
        for ep in eps:
            kept = valid[:ep]; ti = kept[-1]+16
            if ti >= 137 or np.isnan(curve[ti]): continue
            n = ep; raw = vals[max(0,n-SEQ_LEN):n]
            if len(raw) < SEQ_LEN:
                raw = np.concatenate([np.full(SEQ_LEN-len(raw), raw[0], np.float32), raw])
            last_val = float(raw[-1])
            delta    = float(curve[ti]) - last_val
            seqs.append(raw); lids.append(lid)
            n_obs_a.append(min(n,50)/50.0)
            last_anc_a.append(float(ANCHORS_f[kept[-1]])/10000.0)
            last_vals.append(last_val)
            targets_delta.append(delta)
    seqs_a = np.stack(seqs).astype(np.float32)
    meta   = np.column_stack([lids, n_obs_a, last_anc_a]).astype(np.float32)
    lv_a   = np.array(last_vals, dtype=np.float32)
    tgt_a  = np.array(targets_delta, dtype=np.float32)
    return seqs_a, meta, lv_a, tgt_a


print("Building datasets...")
tb = time.time()
tr_s, tr_m, tr_lv, tr_td = build_examples(train_idx, multi_truncate=True)
ca_s, ca_m, ca_lv, ca_td = build_examples(cal_idx,   multi_truncate=False)
te_s, te_m, te_lv, te_td = build_examples(test_idx,  multi_truncate=False)
print(f"  Train={len(tr_td)}, Cal={len(ca_td)}, Test={len(te_td)}  ({time.time()-tb:.1f}s)")

ca_yt = ca_lv + ca_td
te_yt = te_lv + te_td

def to_gpu(*arrs): return [torch.from_numpy(a).to(DEVICE) for a in arrs]
tr_s_g, tr_m_g, tr_td_g = to_gpu(tr_s, tr_m, tr_td); tr_l_g = tr_m_g[:,0].long()
ca_s_g, ca_m_g, ca_td_g, ca_lv_g = to_gpu(ca_s, ca_m, ca_td, ca_lv); ca_l_g = ca_m_g[:,0].long()
te_s_g, te_m_g, te_td_g, te_lv_g = to_gpu(te_s, te_m, te_td, te_lv); te_l_g = te_m_g[:,0].long()
ca_yt_g = ca_lv_g + ca_td_g
te_yt_g = te_lv_g + te_td_g


class ResBlock(nn.Module):
    def __init__(self, ch, k=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch),
        )
    def forward(self, x): return torch.relu(self.net(x) + x)

class CurveNet(nn.Module):
    def __init__(self, n_learners=12, emb_dim=16, ch=64):
        super().__init__()
        self.emb  = nn.Embedding(n_learners, emb_dim)
        self.stem = nn.Sequential(nn.Conv1d(1, ch, 5, padding=2), nn.BatchNorm1d(ch), nn.ReLU())
        self.body = nn.Sequential(ResBlock(ch), ResBlock(ch), ResBlock(ch), ResBlock(ch))
        self.pool = nn.AdaptiveAvgPool1d(8)
        head_in = ch*8 + emb_dim + 2
        self.head = nn.Sequential(
            nn.Linear(head_in, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.05),
            nn.Linear(128, 1),
        )
    def forward(self, seq, lid, meta):
        x = self.stem(seq.unsqueeze(1)); x = self.body(x); x = self.pool(x).flatten(1)
        return self.head(torch.cat([x, self.emb(lid), meta[:,1:]], 1)).squeeze(1)


def train_model(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    mdl = CurveNet().to(DEVICE)
    dl  = DataLoader(TensorDataset(tr_s_g, tr_l_g, tr_m_g, tr_td_g),
                     batch_size=BATCH, shuffle=True, drop_last=False,
                     generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, epochs=MAX_EPOCH,
                                              steps_per_epoch=len(dl), pct_start=0.1)
    scaler = torch.amp.GradScaler()
    best_cal = 999; best_st = None; no_imp = 0

    for epoch in range(MAX_EPOCH):
        mdl.train()
        for sb, lb, mb, td_b in dl:
            with torch.amp.autocast(device_type="cuda"):
                delta_pred = mdl(sb, lb, mb)
                loss = nn.functional.huber_loss(delta_pred, td_b, delta=0.03)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sch.step()

        mdl.eval()
        with torch.no_grad():
            cd = mdl(ca_s_g, ca_l_g, ca_m_g)
            cy = ca_lv_g + cd
            cm = torch.abs(cy - ca_yt_g).mean().item()
        if cm < best_cal:
            best_cal = cm; best_st = {k: v.clone() for k, v in mdl.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
        if no_imp >= PATIENCE:
            break

    mdl.load_state_dict(best_st)
    return mdl, best_cal


# ── Train 10-model ensemble ──────────────────────────────────────────────
print(f"\n=== Training {N_ENS} models ===")
models = []
for i, seed in enumerate(SEEDS):
    ts = time.time()
    print(f"\nModel {i+1}/{N_ENS} (seed={seed})...")
    mdl, best_cal = train_model(seed=seed)
    mdl.eval()
    models.append(mdl)
    with torch.no_grad():
        td_p = mdl(te_s_g, te_l_g, te_m_g)
        ty_p = te_lv_g + td_p
        mae  = torch.abs(ty_p - te_yt_g).mean().item()
    print(f"  best_cal_MAE={best_cal:.4f}  test_MAE={mae:.4f}  ({time.time()-ts:.0f}s)")


# ── Ensemble evaluation ──────────────────────────────────────────────────
print("\n=== Ensemble evaluation ===")
with torch.no_grad():
    ca_delta_preds = torch.stack([m(ca_s_g, ca_l_g, ca_m_g) for m in models]).mean(0)
    te_delta_preds = torch.stack([m(te_s_g, te_l_g, te_m_g) for m in models]).mean(0)

ca_y_ens = ca_lv_g + ca_delta_preds
te_y_ens = te_lv_g + te_delta_preds
print(f"Cal MAE (ens):  {torch.abs(ca_y_ens - ca_yt_g).mean():.4f}")
print(f"Test MAE (ens): {torch.abs(te_y_ens - te_yt_g).mean():.4f}")

# Compare with 3-model ensemble
print("\n--- Subsets ---")
with torch.no_grad():
    te3 = torch.stack([m(te_s_g, te_l_g, te_m_g) for m in models[:3]]).mean(0)
    te5 = torch.stack([m(te_s_g, te_l_g, te_m_g) for m in models[:5]]).mean(0)
print(f"3-model MAE:  {torch.abs(te_lv_g + te3 - te_yt_g).mean():.4f}")
print(f"5-model MAE:  {torch.abs(te_lv_g + te5 - te_yt_g).mean():.4f}")
print(f"10-model MAE: {torch.abs(te_y_ens - te_yt_g).mean():.4f}")

# Sigma calibration
print("\n=== Sigma calibration ===")
best_sigma = 0.011; best_nll = 999
for s_int in range(5, 40):
    s = s_int / 1000.0
    pmfs = truncnorm_pmf_batch(ca_y_ens, torch.full_like(ca_y_ens, s))
    nll, _, _ = compute_nll(pmfs, ca_yt_g)
    if nll < best_nll: best_nll = nll; best_sigma = s
print(f"  Best sigma={best_sigma:.3f}  cal_NLL={best_nll:.3f}")

pmfs = truncnorm_pmf_batch(te_y_ens, torch.full_like(te_y_ens, best_sigma))
te_nll, te_mean, _ = compute_nll(pmfs, te_yt_g)
print(f"  Test NLL={te_nll:.3f} (mean={te_mean:.3f})  gap={te_nll-best_nll:+.3f}")

# Save
torch.save({
    "states": [m.state_dict() for m in models],
    "sigma": best_sigma, "seq_len": SEQ_LEN,
    "seeds": SEEDS,
}, "experiments/exp037_ensemble.pt")

# ── Generate submission ──────────────────────────────────────────────────
print("\n=== Generating submission ===")
eval_data, eval_learner = load_eval()
n_eval = len(eval_data)
sub_pmfs = np.zeros((n_eval, N_BINS), dtype=np.float32)

for i in range(n_eval):
    curve = eval_data[i]
    obs_idx, obs_vals = get_observed(curve)
    lid = int(eval_learner[i])

    if len(obs_idx) < 1:
        sub_pmfs[i] = np.ones(N_BINS) / N_BINS
        continue

    vals = obs_vals.astype(np.float32)
    n = len(vals)
    raw = (vals[-SEQ_LEN:] if n >= SEQ_LEN
           else np.concatenate([np.full(SEQ_LEN - n, vals[0], np.float32), vals]))

    seq = torch.from_numpy(raw).unsqueeze(0).to(DEVICE)
    meta = torch.tensor(
        [[lid, min(n, 50) / 50.0, float(ANCHORS_f[obs_idx[-1]]) / 10000.0]],
        device=DEVICE
    )
    lid_t = torch.tensor([lid], dtype=torch.long, device=DEVICE)
    lv = torch.tensor([float(raw[-1])], device=DEVICE)

    with torch.no_grad():
        delta = torch.stack([m(seq, lid_t, meta) for m in models]).mean(0)
    pmf = truncnorm_pmf_batch(lv + delta, torch.full_like(lv, best_sigma))[0].cpu().numpy()
    sub_pmfs[i] = pmf

OUT_DIR.mkdir(parents=True, exist_ok=True)
out_path = OUT_DIR / f"exp037_ens{N_ENS}_s{best_sigma:.3f}.csv"
make_submission(sub_pmfs, out_path)
print(f"\nTotal time: {time.time()-t0:.1f}s")
