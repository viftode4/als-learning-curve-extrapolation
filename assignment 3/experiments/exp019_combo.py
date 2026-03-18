"""EXP-019: Power combo — delta + 3-channel + richer meta + hetero-sigma + 5-model ensemble.

Combines the best ideas from all previous experiments:
- Delta prediction: target = y_target - last_val  [exp016, proven: +0.058 Kaggle]
- 3-channel input: [raw, first_diff, log_relative]  [exp013, untested result]
- Richer meta features: last_val, slope_5pt, spread_10pt, rel_progress  [exp015]
- Two-phase training: Huber warmup → per-sample NLL  [exp013]
- Larger model: 6 ResBlocks, 96 channels  [exp013]
- 5-model ensemble  [exp015]

Key hypothesis: combining delta prediction with heteroscedastic sigma should give both
better point estimates AND better calibrated uncertainty.
"""
import sys, time, math
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from src.data import load_train, ANCHORS
from src.fast_knn import truncnorm_pmf_batch, compute_nll, DEVICE

t0 = time.time()
SEQ_LEN  = 50
META_DIM = 7   # [lid, n_obs, last_anchor, last_val, slope, spread, rel_progress]
ANCHORS_f = ANCHORS.astype(np.float32)

print(f"Device: {DEVICE}")
data, learner = load_train()

# Same stratified 3-way split as all previous experiments (seed=42)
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
    """3-channel sequences + rich meta, target = delta = y_target - last_val."""
    ch0, ch1, ch2, metas, last_vals, deltas = [], [], [], [], [], []
    for ci in curve_indices:
        curve = data[ci]; valid = np.where(~np.isnan(curve))[0]
        if len(valid) < 17: continue
        lid = int(learner[ci]); vals = curve[valid].astype(np.float32)
        eps = range(max(10, len(valid)-SEQ_LEN), len(valid)-16+1) if multi_truncate else [len(valid)-16]
        for ep in eps:
            kept = valid[:ep]; ti = kept[-1] + 16
            if ti >= 137 or np.isnan(curve[ti]): continue
            n = ep
            raw = vals[max(0, n-SEQ_LEN):n]
            if len(raw) < SEQ_LEN:
                raw = np.concatenate([np.full(SEQ_LEN-len(raw), raw[0], np.float32), raw])

            # 3 channels
            diff_ch = np.concatenate([[0.0], np.diff(raw)]).astype(np.float32)
            first_raw = max(float(raw[0]), 0.001)
            log_rel   = np.log(np.maximum(raw, 0.001) / first_raw).astype(np.float32)

            # Rich meta features
            last_val = float(raw[-1])
            k = min(5, len(raw) - 1)
            if k >= 2:
                lx = np.arange(k, dtype=np.float32)
                ly = np.log(np.maximum(raw[-k:], 0.001))
                mx, my = lx.mean(), ly.mean()
                slope = float(np.sum((lx-mx)*(ly-my)) / (np.sum((lx-mx)**2) + 1e-8))
                slope = float(np.clip(slope, -3.0, 0.0))
            else:
                slope = -0.3
            spread    = float(np.std(raw[-min(10, len(raw)):])) if len(raw) > 1 else 0.01
            first_all = max(float(vals[0]), 0.001)
            rel_prog  = float(min((first_all - last_val) / first_all, 1.0))
            delta     = float(curve[ti]) - last_val

            ch0.append(raw); ch1.append(diff_ch); ch2.append(log_rel)
            metas.append([
                lid,
                min(n, SEQ_LEN) / SEQ_LEN,          # n_obs fraction
                float(ANCHORS_f[kept[-1]]) / 10000.0, # last anchor
                last_val,                              # ← direct signal to model
                (slope + 3.0) / 3.0,                  # slope → [0,1]
                min(spread * 50, 1.0),                 # spread, capped
                rel_prog,                              # relative progress
            ])
            last_vals.append(last_val); deltas.append(delta)

    seqs_a = np.stack([np.stack(ch0), np.stack(ch1), np.stack(ch2)], axis=1).astype(np.float32)
    meta_a = np.array(metas, dtype=np.float32)
    lv_a   = np.array(last_vals, dtype=np.float32)
    td_a   = np.array(deltas, dtype=np.float32)
    return seqs_a, meta_a, lv_a, td_a


print("Building datasets...")
tb = time.time()
tr_s, tr_m, tr_lv, tr_td = build_examples(train_idx, multi_truncate=True)
ca_s, ca_m, ca_lv, ca_td = build_examples(cal_idx,   multi_truncate=False)
te_s, te_m, te_lv, te_td = build_examples(test_idx,  multi_truncate=False)
print(f"  Train={len(tr_td)}, Cal={len(ca_td)}, Test={len(te_td)}  ({time.time()-tb:.1f}s)")
print(f"  Seq shape: {tr_s.shape}  Meta shape: {tr_m.shape}")

# Training data on CPU (3ch x 50 x 830k ≈ large); eval data on GPU
def to_gpu(*arrs): return [torch.from_numpy(a).to(DEVICE) for a in arrs]

tr_s_cpu  = torch.from_numpy(tr_s)
tr_m_cpu  = torch.from_numpy(tr_m)
tr_td_cpu = torch.from_numpy(tr_td)
tr_l_cpu  = tr_m_cpu[:, 0].long()

ca_s_g, ca_m_g, ca_lv_g, ca_td_g = to_gpu(ca_s, ca_m, ca_lv, ca_td)
te_s_g, te_m_g, te_lv_g, te_td_g = to_gpu(te_s, te_m, te_lv, te_td)
ca_l_g = ca_m_g[:, 0].long(); te_l_g = te_m_g[:, 0].long()
ca_yt_g = ca_lv_g + ca_td_g; te_yt_g = te_lv_g + te_td_g


# ── Model ─────────────────────────────────────────────────────────────────────
class ResBlock(nn.Module):
    def __init__(self, ch, k=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch),
        )
    def forward(self, x): return torch.relu(self.net(x) + x)


class CurveNet019(nn.Module):
    SIGMA_SAFE = 0.025  # safety component prevents sigma collapse

    def __init__(self, n_learners=12, emb_dim=16, ch=96):
        super().__init__()
        self.emb  = nn.Embedding(n_learners, emb_dim)
        # 3-channel stem
        self.stem = nn.Sequential(nn.Conv1d(3, ch, 5, padding=2), nn.BatchNorm1d(ch), nn.ReLU())
        self.body = nn.Sequential(*[ResBlock(ch) for _ in range(6)])
        self.pool = nn.AdaptiveAvgPool1d(8)
        head_in   = ch * 8 + emb_dim + (META_DIM - 1)  # subtract lid (handled by emb)

        self.loc_head = nn.Sequential(
            nn.Linear(head_in, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.05),
            nn.Linear(128, 1),
        )
        self.sig_head = nn.Sequential(
            nn.Linear(head_in, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )
        # Bias init: predict log(0.015) ≈ -4.2 → sigma starts near 0.015
        self.sig_head[-1].bias.data.fill_(math.log(0.015))

    def encode(self, seq, lid, meta):
        # seq: (N, 3, SEQ_LEN)
        x = self.stem(seq); x = self.body(x); x = self.pool(x).flatten(1)
        return torch.cat([x, self.emb(lid), meta[:, 1:]], 1)

    def forward(self, seq, lid, meta):
        feat = self.encode(seq, lid, meta)
        loc  = self.loc_head(feat).squeeze(1)
        sig_learned = torch.clamp(torch.exp(self.sig_head(feat).squeeze(1)), 0.003, 0.15)
        sig = 0.85 * sig_learned + 0.15 * self.SIGMA_SAFE  # mixture safety
        return loc, sig


# ── Training ─────────────────────────────────────────────────────────────────
def train_model(seed):
    torch.manual_seed(seed); np.random.seed(seed)
    mdl = CurveNet019().to(DEVICE)
    if seed == 0:
        print(f"  Model params: {sum(p.numel() for p in mdl.parameters()):,}")

    dl = DataLoader(TensorDataset(tr_s_cpu, tr_l_cpu, tr_m_cpu, tr_td_cpu),
                    batch_size=2048, shuffle=True, drop_last=False,
                    pin_memory=(DEVICE.type == "cuda"), num_workers=0,
                    generator=torch.Generator().manual_seed(seed))

    sig_params  = list(mdl.sig_head.parameters())
    sig_ids     = {id(p) for p in sig_params}
    base_params = [p for p in mdl.parameters() if id(p) not in sig_ids]

    # ── Phase 1: Huber warmup (20 epochs) ──
    print("  Phase 1: Huber warmup (20 ep)...")
    opt1 = torch.optim.AdamW(mdl.parameters(), lr=1e-3, weight_decay=1e-3)
    sch1 = torch.optim.lr_scheduler.OneCycleLR(opt1, max_lr=2e-3, epochs=20,
                                               steps_per_epoch=len(dl), pct_start=0.1)
    for epoch in range(20):
        mdl.train()
        for sb, lb, mb, td_b in dl:
            sb, lb, mb, td_b = sb.to(DEVICE), lb.to(DEVICE), mb.to(DEVICE), td_b.to(DEVICE)
            loc, _ = mdl(sb, lb, mb)
            loss = nn.functional.huber_loss(loc, td_b, delta=0.03)
            opt1.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            opt1.step(); sch1.step()
        if epoch in (9, 19):
            mdl.eval()
            with torch.no_grad():
                cd, _ = mdl(ca_s_g, ca_l_g, ca_m_g)
                mae = torch.abs(ca_lv_g + cd - ca_yt_g).mean().item()
            print(f"    ep {epoch:2d}: cal_MAE={mae:.4f}")

    # ── Phase 2: NLL fine-tuning (80 epochs, per-sample sigma) ──
    print("  Phase 2: NLL fine-tuning (80 ep)...")
    opt2 = torch.optim.AdamW([
        {"params": base_params, "lr": 3e-4},
        {"params": sig_params,  "lr": 1e-4},
    ], weight_decay=1e-3)
    sch2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=80)

    best_nll = 999; best_st = None; no_imp = 0
    for epoch in range(80):
        mdl.train()
        for sb, lb, mb, td_b in dl:
            sb, lb, mb, td_b = sb.to(DEVICE), lb.to(DEVICE), mb.to(DEVICE), td_b.to(DEVICE)
            loc, sig = mdl(sb, lb, mb)
            # Gaussian NLL on delta, clamped for stability
            nll = 0.5 * torch.log(2 * math.pi * sig**2) + (td_b - loc)**2 / (2 * sig**2)
            loss = torch.clamp(nll, -4.0, 7.0).mean()
            opt2.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 0.5)
            opt2.step()
        sch2.step()

        mdl.eval()
        with torch.no_grad():
            cd, cs = mdl(ca_s_g, ca_l_g, ca_m_g)
            cy = ca_lv_g + cd
            pmfs = truncnorm_pmf_batch(cy, cs)
            cal_nll, _, _ = compute_nll(pmfs, ca_yt_g)
        if cal_nll < best_nll:
            best_nll = cal_nll
            best_st  = {k: v.clone() for k, v in mdl.state_dict().items()}
            no_imp   = 0
        else:
            no_imp += 1
        if epoch % 10 == 0 or no_imp == 0:
            print(f"    ep {epoch:2d}: cal_NLL={cal_nll:.3f}{'  *' if no_imp == 0 else ''}")
        if no_imp >= 15:
            print(f"    Early stop at epoch {epoch}"); break

    mdl.load_state_dict(best_st)
    return mdl, best_nll


N_ENS = 5
print(f"\n--- Training {N_ENS} models (CurveNet019, 6-block 96ch, 2-phase NLL) ---")
models = []
for i in range(N_ENS):
    print(f"\nModel {i+1}/{N_ENS} (seed={i})...")
    mdl, best_nll = train_model(seed=i)
    mdl.eval(); models.append(mdl)
    with torch.no_grad():
        td_p, sig_p = mdl(te_s_g, te_l_g, te_m_g)
        mae = torch.abs(te_lv_g + td_p - te_yt_g).mean().item()
        sig_med = sig_p.median().item()
    print(f"  cal_NLL={best_nll:.3f}  test_MAE={mae:.4f}  σ_med={sig_med:.4f}")


# ── Ensemble evaluation ───────────────────────────────────────────────────────
print("\n--- Ensemble evaluation ---")
with torch.no_grad():
    ca_out = [m(ca_s_g, ca_l_g, ca_m_g) for m in models]
    te_out = [m(te_s_g, te_l_g, te_m_g) for m in models]

ca_locs = torch.stack([o[0] for o in ca_out]).mean(0)
ca_sigs = torch.stack([o[1] for o in ca_out]).mean(0)
te_locs = torch.stack([o[0] for o in te_out]).mean(0)
te_sigs = torch.stack([o[1] for o in te_out]).mean(0)

ca_yp = ca_lv_g + ca_locs; te_yp = te_lv_g + te_locs
print(f"Cal MAE:  {torch.abs(ca_yp - ca_yt_g).mean():.4f}")
print(f"Test MAE: {torch.abs(te_yp - te_yt_g).mean():.4f}")

# Evaluate with learned per-sample sigma
pmfs_ca = truncnorm_pmf_batch(ca_yp, ca_sigs)
pmfs_te = truncnorm_pmf_batch(te_yp, te_sigs)
cal_nll_learned, _, _ = compute_nll(pmfs_ca, ca_yt_g)
te_nll_learned, _, _  = compute_nll(pmfs_te, te_yt_g)
print(f"Cal NLL  (learned σ, med={ca_sigs.median():.4f}): {cal_nll_learned:.3f}")
print(f"Test NLL (learned σ, med={te_sigs.median():.4f}): {te_nll_learned:.3f}")
print(f"  gap: {te_nll_learned - cal_nll_learned:+.3f}")

# Also grid-search global sigma (in case global beats learned)
print("\n--- Global sigma calibration ---")
best_sigma = 0.013; best_nll_gs = 999
for s in [x/1000 for x in range(5, 40)]:
    pmfs = truncnorm_pmf_batch(ca_yp, torch.full_like(ca_yp, s))
    nll, _, _ = compute_nll(pmfs, ca_yt_g)
    if nll < best_nll_gs: best_nll_gs = nll; best_sigma = s
pmfs_te_gs = truncnorm_pmf_batch(te_yp, torch.full_like(te_yp, best_sigma))
te_nll_gs, _, _ = compute_nll(pmfs_te_gs, te_yt_g)
print(f"Global σ={best_sigma:.3f}  cal_NLL={best_nll_gs:.3f}  test_NLL={te_nll_gs:.3f}")

# Pick the better approach
use_learned = cal_nll_learned < best_nll_gs
best_te_nll = te_nll_learned if use_learned else te_nll_gs
print(f"\n=== BEST TEST NLL: {best_te_nll:.3f} (using {'learned' if use_learned else 'global'} σ) ===")
print(f"EXP-016 local baseline: 3.814")
print(f"EXP-016 Kaggle:        3.837")
print(f"EXP-011 Kaggle (best): 3.895")

torch.save({
    "states": [m.state_dict() for m in models],
    "sigma": best_sigma,
    "use_learned_sigma": use_learned,
    "seq_len": SEQ_LEN,
    "meta_dim": META_DIM,
}, "experiments/exp019_model.pt")
print(f"\nSaved: experiments/exp019_model.pt")
print(f"Total time: {time.time()-t0:.1f}s")
