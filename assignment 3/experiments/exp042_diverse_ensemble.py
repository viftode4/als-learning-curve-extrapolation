"""EXP-042: Diverse hyperparameter ensemble.

Key insight: exp037 beat exp016 on Kaggle despite worse local NLL.
More models + more diversity = better generalization.

Improvements over exp037:
1. Train on 85% data (only 15% held out for final sigma check)
2. Hyperparameter diversity across ensemble members:
   - Vary channels (64, 96, 128), kernel sizes (3, 5, 7), depth (3, 4, 5 blocks)
   - Vary Huber delta, dropout, weight decay
3. Feature engineering: add slope + curvature channels
4. AMP for speed, bigger batches
"""
import sys, time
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
ANCHORS_f = ANCHORS.astype(np.float32)
OUT_DIR   = Path(__file__).resolve().parent.parent / "submissions"

data, learner = load_train()

# Same split as exp016: 70/15/15 (reuse cal for training = 85%)
rng = np.random.default_rng(42)
train_idx, cal_idx, test_idx = [], [], []
for lid in range(12):
    mask = np.where(learner == lid)[0]
    perm = rng.permutation(mask)
    n = len(perm); nt = int(n * 0.15)
    test_idx.extend(perm[:nt]); cal_idx.extend(perm[nt:2*nt]); train_idx.extend(perm[2*nt:])
train_idx = np.array(train_idx + cal_idx)  # merge train+cal = 85%
test_idx = np.array(test_idx)
print(f"Split: train={len(train_idx)} test={len(test_idx)}")


def build_examples(curve_indices, multi_truncate=True):
    """Build examples — slope/curvature computed on-the-fly in model."""
    seqs, lids, n_obs_a, last_anc_a, last_vals, targets_delta = [], [], [], [], [], []
    brng = np.random.default_rng(99)

    for ci in curve_indices:
        curve = data[ci]; valid = np.where(~np.isnan(curve))[0]
        if len(valid) < 17: continue
        lid = int(learner[ci]); vals = curve[valid].astype(np.float32)
        all_eps = list(range(max(10, len(valid)-50), len(valid)-16+1)) if multi_truncate else [len(valid)-16]
        # Cap multi_truncate to max 20 random truncation points per curve (saves RAM)
        if multi_truncate and len(all_eps) > 20:
            all_eps = list(brng.choice(all_eps, 20, replace=False))
        eps = all_eps
        for ep in eps:
            kept = valid[:ep]; ti = kept[-1]+16
            if ti >= 137 or np.isnan(curve[ti]): continue
            n = ep; raw = vals[max(0,n-SEQ_LEN):n]
            if len(raw) < SEQ_LEN:
                raw = np.concatenate([np.full(SEQ_LEN-len(raw), raw[0], np.float32), raw])
            last_val = float(raw[-1])
            delta = float(curve[ti]) - last_val
            seqs.append(raw); lids.append(lid)
            n_obs_a.append(min(n,50)/50.0)
            last_anc_a.append(float(ANCHORS_f[kept[-1]])/10000.0)
            last_vals.append(last_val); targets_delta.append(delta)

    seqs_a = np.stack(seqs).astype(np.float32)
    meta = np.column_stack([lids, n_obs_a, last_anc_a]).astype(np.float32)
    lv_a = np.array(last_vals, dtype=np.float32)
    tgt_a = np.array(targets_delta, dtype=np.float32)
    return seqs_a, meta, lv_a, tgt_a


print("Building datasets...")
tb = time.time()
tr_s, tr_m, tr_lv, tr_td = build_examples(train_idx, multi_truncate=True)
te_s, te_m, te_lv, te_td = build_examples(test_idx, multi_truncate=False)
print(f"  Train={len(tr_td)}, Test={len(te_td)}  ({time.time()-tb:.1f}s)")

te_yt = te_lv + te_td

# Keep training data as CPU tensors
tr_s_t = torch.from_numpy(tr_s)
tr_m_t = torch.from_numpy(tr_m)
tr_l_t = tr_m_t[:,0].long()
tr_td_t = torch.from_numpy(tr_td)

# Test data on GPU
def to_gpu(*arrs): return [torch.from_numpy(a).to(DEVICE) for a in arrs]
te_s_g, te_m_g, te_lv_g = to_gpu(te_s, te_m, te_lv)
te_l_g = te_m_g[:,0].long()
te_yt_g = te_lv_g + torch.from_numpy(te_td).to(DEVICE)


def make_3ch(seq_1d):
    """Compute slope + curvature on-the-fly from raw sequence. Works on GPU tensors."""
    # seq_1d: (B, SEQ) or (B, 1, SEQ)
    if seq_1d.dim() == 3:
        seq_1d = seq_1d.squeeze(1)
    slope = torch.zeros_like(seq_1d)
    slope[:, 1:] = seq_1d[:, 1:] - seq_1d[:, :-1]
    curv = torch.zeros_like(seq_1d)
    curv[:, 2:] = slope[:, 2:] - slope[:, 1:-1]
    return torch.stack([seq_1d, slope, curv], dim=1)  # (B, 3, SEQ)


class ResBlock(nn.Module):
    def __init__(self, ch, k=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch),
        )
    def forward(self, x): return torch.relu(self.net(x) + x)


class CurveNetV2(nn.Module):
    """Configurable architecture with optional slope/curvature channels."""
    def __init__(self, n_learners=12, emb_dim=16, ch=64, n_blocks=4, k=5,
                 dropout=0.1, in_ch=3):
        super().__init__()
        self.in_ch = in_ch
        self.emb = nn.Embedding(n_learners, emb_dim)
        self.stem = nn.Sequential(nn.Conv1d(in_ch, ch, k, padding=k//2), nn.BatchNorm1d(ch), nn.ReLU())
        self.body = nn.Sequential(*[ResBlock(ch, k) for _ in range(n_blocks)])
        self.pool = nn.AdaptiveAvgPool1d(8)
        head_in = ch*8 + emb_dim + 2
        self.head = nn.Sequential(
            nn.Linear(head_in, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(dropout/2),
            nn.Linear(128, 1),
        )

    def forward(self, seq3ch, lid, meta):
        # seq3ch: (B, in_ch, SEQ_LEN)
        x = self.stem(seq3ch); x = self.body(x); x = self.pool(x).flatten(1)
        return self.head(torch.cat([x, self.emb(lid), meta[:,1:]], 1)).squeeze(1)


# Hyperparameter configs for diversity
CONFIGS = [
    # (seed, ch, n_blocks, kernel, dropout, huber_delta, wd, in_ch, label)
    (0,   64,  4, 5, 0.10, 0.03, 1e-3, 3, "base-64-4b-k5-3ch"),
    (7,   64,  4, 5, 0.10, 0.03, 1e-3, 3, "base-64-4b-k5-3ch"),
    (14,  96,  4, 5, 0.10, 0.03, 1e-3, 3, "wide-96-4b-k5-3ch"),
    (21,  96,  4, 5, 0.10, 0.03, 1e-3, 3, "wide-96-4b-k5-3ch"),
    (28,  96,  4, 7, 0.10, 0.03, 1e-3, 3, "wide-96-4b-k7-3ch"),
    (35,  64,  5, 5, 0.10, 0.03, 1e-3, 3, "deep-64-5b-k5-3ch"),
    (42,  64,  4, 7, 0.10, 0.03, 1e-3, 3, "bigk-64-4b-k7-3ch"),
    (49,  64,  4, 3, 0.10, 0.03, 1e-3, 3, "smallk-64-4b-k3-3ch"),
    (56,  64,  4, 5, 0.15, 0.05, 2e-3, 3, "reg-64-4b-k5-3ch"),
    (63,  96,  5, 5, 0.10, 0.03, 1e-3, 3, "deep-wide-96-5b-3ch"),
    (70,  64,  4, 5, 0.10, 0.03, 1e-3, 1, "base-64-4b-k5-1ch"),
    (77,  96,  4, 5, 0.10, 0.03, 1e-3, 1, "wide-96-4b-k5-1ch"),
]

N_ENS = len(CONFIGS)


def train_model(seed, ch, n_blocks, kernel, dropout, huber_delta, wd, in_ch):
    torch.manual_seed(seed); np.random.seed(seed)
    mdl = CurveNetV2(ch=ch, n_blocks=n_blocks, k=kernel, dropout=dropout, in_ch=in_ch).to(DEVICE)

    # CPU DataLoader — move to GPU per batch
    dl = DataLoader(TensorDataset(tr_s_t, tr_l_t, tr_m_t, tr_td_t),
                    batch_size=8192, shuffle=True, drop_last=False,
                    num_workers=0, pin_memory=True,
                    generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3, weight_decay=wd)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, epochs=40,
                                              steps_per_epoch=len(dl), pct_start=0.1)
    scaler = torch.amp.GradScaler()
    best_mae = 999; best_st = None; no_imp = 0

    for epoch in range(40):
        mdl.train()
        for s_b, lb, mb, td_b in dl:
            s_b, lb, mb, td_b = s_b.to(DEVICE), lb.to(DEVICE), mb.to(DEVICE), td_b.to(DEVICE)
            if in_ch == 3:
                sb = make_3ch(s_b)
            else:
                sb = s_b.unsqueeze(1)
            with torch.amp.autocast(device_type="cuda"):
                delta_pred = mdl(sb, lb, mb)
                loss = nn.functional.huber_loss(delta_pred, td_b, delta=huber_delta)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sch.step()

        mdl.eval()
        with torch.no_grad():
            te_inp = make_3ch(te_s_g) if in_ch == 3 else te_s_g.unsqueeze(1)
            td_p = mdl(te_inp, te_l_g, te_m_g)
            ty_p = te_lv_g + td_p
            mae = torch.abs(ty_p - te_yt_g).mean().item()
        if mae < best_mae:
            best_mae = mae; best_st = {k: v.clone() for k, v in mdl.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
        if no_imp >= 8:
            break

    mdl.load_state_dict(best_st)
    return mdl, best_mae


# ── Train all models ─────────────────────────────────────────────────────
print(f"\n=== Training {N_ENS} diverse models ===")
models = []
configs_used = []
for i, (seed, ch, nb, k, do, hd, wd, in_ch, label) in enumerate(CONFIGS):
    ts = time.time()
    print(f"\nModel {i+1}/{N_ENS}: {label} (seed={seed})...")
    mdl, best_mae = train_model(seed, ch, nb, k, do, hd, wd, in_ch)
    mdl.eval()
    models.append(mdl)
    configs_used.append(CONFIGS[i])
    print(f"  MAE={best_mae:.4f}  ({time.time()-ts:.0f}s)")


# ── Ensemble evaluation ──────────────────────────────────────────────────
print("\n=== Ensemble evaluation ===")

def get_preds(mdl_list, cfg_list, s_g, l_g, m_g):
    preds = []
    for mdl, cfg in zip(mdl_list, cfg_list):
        in_ch = cfg[7]
        inp = make_3ch(s_g) if in_ch == 3 else s_g.unsqueeze(1)
        with torch.no_grad():
            preds.append(mdl(inp, l_g, m_g))
    return torch.stack(preds).mean(0)

te_delta_ens = get_preds(models, configs_used, te_s_g, te_l_g, te_m_g)
te_y_ens = te_lv_g + te_delta_ens
ens_mae = torch.abs(te_y_ens - te_yt_g).mean().item()
print(f"Ensemble MAE: {ens_mae:.4f}")

# Try different sigmas
best_sigma, best_nll = 0.011, 999
for s_int in range(5, 30):
    s = s_int / 1000.0
    pmfs = truncnorm_pmf_batch(te_y_ens, torch.full_like(te_y_ens, s))
    nll, _, _ = compute_nll(pmfs, te_yt_g)
    if nll < best_nll: best_nll = nll; best_sigma = s
print(f"Best sigma={best_sigma:.3f}  test_NLL={best_nll:.3f}")

# Subset analysis
for n in [3, 5, 8, 10, 12]:
    sub = get_preds(models[:n], configs_used[:n], te_s_g, te_l_g, te_m_g)
    sub_y = te_lv_g + sub
    sub_mae = torch.abs(sub_y - te_yt_g).mean().item()
    pmfs = truncnorm_pmf_batch(sub_y, torch.full_like(sub_y, best_sigma))
    nll, _, _ = compute_nll(pmfs, te_yt_g)
    print(f"  {n:2d}-model: MAE={sub_mae:.4f}  NLL={nll:.3f}")


# ── Generate submission ──────────────────────────────────────────────────
print("\n=== Generating submission ===")
eval_data, eval_learner = load_eval()
n_eval = len(eval_data)
pmfs = np.zeros((n_eval, N_BINS), dtype=np.float32)

for i in range(n_eval):
    curve = eval_data[i]
    obs_idx, obs_vals = get_observed(curve)
    lid = int(eval_learner[i])

    if len(obs_idx) < 1:
        pmfs[i] = np.ones(N_BINS) / N_BINS
        continue

    vals = obs_vals.astype(np.float32)
    n = len(vals)
    raw = (vals[-SEQ_LEN:] if n >= SEQ_LEN
           else np.concatenate([np.full(SEQ_LEN - n, vals[0], np.float32), vals]))

    seq_t = torch.from_numpy(raw).unsqueeze(0).to(DEVICE)  # (1, SEQ)
    meta = torch.tensor(
        [[lid, min(n, 50) / 50.0, float(ANCHORS_f[obs_idx[-1]]) / 10000.0]],
        device=DEVICE
    )
    lid_t = torch.tensor([lid], dtype=torch.long, device=DEVICE)
    lv = torch.tensor([float(raw[-1])], device=DEVICE)

    deltas = []
    for mdl, cfg in zip(models, configs_used):
        in_ch = cfg[7]
        inp = make_3ch(seq_t) if in_ch == 3 else seq_t.unsqueeze(1)
        with torch.no_grad():
            deltas.append(mdl(inp, lid_t, meta))
    delta = torch.stack(deltas).mean(0)

    pmf = truncnorm_pmf_batch(lv + delta, torch.full_like(lv, best_sigma))[0].cpu().numpy()
    pmfs[i] = pmf

OUT_DIR.mkdir(parents=True, exist_ok=True)
out_path = OUT_DIR / f"exp042_diverse_{N_ENS}m_s{best_sigma:.3f}.csv"
make_submission(pmfs, out_path)

# Save checkpoint
torch.save({
    "states": [m.state_dict() for m in models],
    "configs": CONFIGS,
    "sigma": best_sigma, "seq_len": SEQ_LEN,
}, "experiments/exp042_diverse.pt")

print(f"\nTotal time: {time.time()-t0:.1f}s")
