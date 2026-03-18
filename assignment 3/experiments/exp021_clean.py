"""
EXP-021: Clean architecture experiment.

Key design:
- EXP-019 architecture: 3-channel (raw/diff/log_rel), 6-block 96ch ResNet, rich meta (7-dim)
- Delta prediction (y_target - last_val)
- ONLY Huber phase (60 epochs with OneCycleLR) — no NLL fine-tuning
- Global sigma calibration on cal set
- 5-model ensemble

Rationale: EXP-019 NLL fine-tuning always early-stops at epoch ~15 and reverts to
Phase 1 weights anyway (Phase 2 hurts NLL). So this is EXP-019 without the broken phase.
The 60-epoch Huber gives better convergence than EXP-019's 20-epoch Phase 1.
"""
import sys, time, math
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from src.data import load_train, ANCHORS
from src.fast_knn import truncnorm_pmf_batch, compute_nll, DEVICE

t0 = time.time()
SEQ_LEN  = 50
META_DIM = 7
ANCHORS_f = ANCHORS.astype(np.float32)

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


def build_examples(curve_indices, multi_truncate=True):
    ch0, ch1, ch2, metas, last_vals, deltas = [], [], [], [], [], []
    for ci in curve_indices:
        curve = data[ci]; valid = np.where(~np.isnan(curve))[0]
        if len(valid) < 17: continue
        lid = int(learner[ci]); vals = curve[valid].astype(np.float32)
        eps = (range(max(10, len(valid) - SEQ_LEN), len(valid) - 16 + 1)
               if multi_truncate else [len(valid) - 16])
        for ep in eps:
            kept = valid[:ep]; ti = kept[-1] + 16
            if ti >= 137 or np.isnan(curve[ti]): continue
            n = ep
            raw = vals[max(0, n - SEQ_LEN):n]
            if len(raw) < SEQ_LEN:
                raw = np.concatenate([np.full(SEQ_LEN - len(raw), raw[0], np.float32), raw])

            diff_ch = np.concatenate([[0.0], np.diff(raw)]).astype(np.float32)
            first_raw = max(float(raw[0]), 0.001)
            log_rel = np.log(np.maximum(raw, 0.001) / first_raw).astype(np.float32)

            last_val = float(raw[-1])
            k = min(5, len(raw) - 1)
            if k >= 2:
                lx = np.arange(k, dtype=np.float32)
                ly = np.log(np.maximum(raw[-k:], 0.001))
                mx, my = lx.mean(), ly.mean()
                slope = float(np.sum((lx - mx) * (ly - my)) / (np.sum((lx - mx) ** 2) + 1e-8))
                slope = float(np.clip(slope, -3.0, 0.0))
            else:
                slope = -0.3
            spread = float(np.std(raw[-min(10, len(raw)):])) if len(raw) > 1 else 0.01
            first_all = max(float(vals[0]), 0.001)
            rel_prog = float(min((first_all - last_val) / first_all, 1.0))
            delta = float(curve[ti]) - last_val

            ch0.append(raw); ch1.append(diff_ch); ch2.append(log_rel)
            metas.append([
                lid, min(n, SEQ_LEN) / SEQ_LEN,
                float(ANCHORS_f[kept[-1]]) / 10000.0,
                last_val, (slope + 3.0) / 3.0,
                min(spread * 50, 1.0), rel_prog,
            ])
            last_vals.append(last_val); deltas.append(delta)

    seqs_a = np.stack([np.stack(ch0), np.stack(ch1), np.stack(ch2)], axis=1).astype(np.float32)
    return (seqs_a, np.array(metas, np.float32),
            np.array(last_vals, np.float32), np.array(deltas, np.float32))


print("Building datasets...")
tb = time.time()
tr_s, tr_m, tr_lv, tr_td = build_examples(train_idx, multi_truncate=True)
ca_s, ca_m, ca_lv, ca_td = build_examples(cal_idx,   multi_truncate=False)
te_s, te_m, te_lv, te_td = build_examples(test_idx,  multi_truncate=False)
print(f"  Train={len(tr_td)}, Cal={len(ca_td)}, Test={len(te_td)}  ({time.time()-tb:.1f}s)")

def to_gpu(*arrs): return [torch.from_numpy(a).to(DEVICE) for a in arrs]
tr_s_cpu  = torch.from_numpy(tr_s)
tr_m_cpu  = torch.from_numpy(tr_m)
tr_td_cpu = torch.from_numpy(tr_td)
tr_l_cpu  = tr_m_cpu[:, 0].long()

ca_s_g, ca_m_g, ca_lv_g, ca_td_g = to_gpu(ca_s, ca_m, ca_lv, ca_td)
te_s_g, te_m_g, te_lv_g, te_td_g = to_gpu(te_s, te_m, te_lv, te_td)
ca_l_g = ca_m_g[:, 0].long(); te_l_g = te_m_g[:, 0].long()
ca_yt_g = ca_lv_g + ca_td_g; te_yt_g = te_lv_g + te_td_g


class ResBlock(nn.Module):
    def __init__(self, ch, k=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch),
        )
    def forward(self, x): return torch.relu(self.net(x) + x)


class CurveNet021(nn.Module):
    def __init__(self, n_learners=12, emb_dim=16, ch=96):
        super().__init__()
        self.emb  = nn.Embedding(n_learners, emb_dim)
        self.stem = nn.Sequential(nn.Conv1d(3, ch, 5, padding=2), nn.BatchNorm1d(ch), nn.ReLU())
        self.body = nn.Sequential(*[ResBlock(ch) for _ in range(6)])
        self.pool = nn.AdaptiveAvgPool1d(8)
        head_in = ch * 8 + emb_dim + (META_DIM - 1)
        self.head = nn.Sequential(
            nn.Linear(head_in, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.05),
            nn.Linear(128, 1),
        )

    def forward(self, seq, lid, meta):
        x = self.stem(seq); x = self.body(x); x = self.pool(x).flatten(1)
        return self.head(torch.cat([x, self.emb(lid), meta[:, 1:]], 1)).squeeze(1)


def train_model(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    mdl = CurveNet021().to(DEVICE)
    if seed == 0:
        print(f"  Model params: {sum(p.numel() for p in mdl.parameters()):,}")

    dl = DataLoader(
        TensorDataset(tr_s_cpu, tr_l_cpu, tr_m_cpu, tr_td_cpu),
        batch_size=2048, shuffle=True, drop_last=False,
        pin_memory=(DEVICE.type == "cuda"), num_workers=0,
        generator=torch.Generator().manual_seed(seed)
    )

    N_EPOCHS = 60
    opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=2e-3, epochs=N_EPOCHS,
        steps_per_epoch=len(dl), pct_start=0.1
    )

    best_mae = 999; best_st = None; no_imp = 0
    for epoch in range(N_EPOCHS):
        mdl.train()
        for sb, lb, mb, td_b in dl:
            sb, lb, mb, td_b = sb.to(DEVICE), lb.to(DEVICE), mb.to(DEVICE), td_b.to(DEVICE)
            loc = mdl(sb, lb, mb)
            loss = F.huber_loss(loc, td_b, delta=0.03)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt.step(); sch.step()

        if (epoch + 1) % 10 == 0:
            mdl.eval()
            with torch.no_grad():
                cd = mdl(ca_s_g, ca_l_g, ca_m_g)
                mae = torch.abs(ca_lv_g + cd - ca_yt_g).mean().item()
            if mae < best_mae:
                best_mae = mae
                best_st = {k: v.clone() for k, v in mdl.state_dict().items()}
                no_imp = 0
                marker = " *"
            else:
                no_imp += 1
                marker = ""
            print(f"    ep {epoch+1:2d}: cal_MAE={mae:.4f}{marker}")
            if no_imp >= 3:
                print(f"    Early stop"); break

    if best_st is not None:
        mdl.load_state_dict(best_st)
    return mdl


N_ENS = 5
print(f"\n--- Training {N_ENS} models (CurveNet021, 6-block 96ch, Huber-only 60ep) ---")
models = []
for i in range(N_ENS):
    print(f"\nModel {i+1}/{N_ENS} (seed={i})...")
    mdl = train_model(seed=i)
    mdl.eval(); models.append(mdl)
    with torch.no_grad():
        td_p = mdl(te_s_g, te_l_g, te_m_g)
        mae = torch.abs(te_lv_g + td_p - te_yt_g).mean().item()
    print(f"  test_MAE={mae:.4f}")


# ── Ensemble evaluation ─────────────────────────────────────────────────────
print("\n--- Ensemble evaluation ---")
with torch.no_grad():
    ca_locs = torch.stack([m(ca_s_g, ca_l_g, ca_m_g) for m in models]).mean(0)
    te_locs = torch.stack([m(te_s_g, te_l_g, te_m_g) for m in models]).mean(0)

ca_yp = ca_lv_g + ca_locs; te_yp = te_lv_g + te_locs
print(f"Cal MAE:  {torch.abs(ca_yp - ca_yt_g).mean():.4f}")
print(f"Test MAE: {torch.abs(te_yp - te_yt_g).mean():.4f}")

# Global sigma calibration on cal set
print("\n--- Global sigma calibration ---")
best_sigma = 0.013; best_nll_gs = 999
for s in [x / 1000 for x in range(5, 40)]:
    pmfs = truncnorm_pmf_batch(ca_yp, torch.full_like(ca_yp, s))
    nll, _, _ = compute_nll(pmfs, ca_yt_g)
    if nll < best_nll_gs: best_nll_gs = nll; best_sigma = s

pmfs_te = truncnorm_pmf_batch(te_yp, torch.full_like(te_yp, best_sigma))
te_nll, _, _ = compute_nll(pmfs_te, te_yt_g)
print(f"Best σ={best_sigma:.3f}  cal_NLL={best_nll_gs:.3f}  test_NLL={te_nll:.3f}")

print(f"\n=== BEST TEST NLL: {te_nll:.3f} (σ={best_sigma:.3f}) ===")
print(f"EXP-016 local: 3.814  Kaggle: 3.837")
print(f"EXP-011 local: 4.005  Kaggle: 3.895")
print(f"Delta vs EXP-016: {te_nll - 3.814:+.3f}")

torch.save({
    "states": [m.state_dict() for m in models],
    "sigma": best_sigma,
    "seq_len": SEQ_LEN,
    "meta_dim": META_DIM,
}, "experiments/exp021_model.pt")
print(f"\nSaved: experiments/exp021_model.pt")
print(f"Total time: {time.time() - t0:.1f}s")
