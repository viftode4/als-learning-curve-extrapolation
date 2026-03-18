"""EXP-045: Multi-anchor auxiliary loss.

Predict at +4, +8, +12, +16 anchors ahead simultaneously.
Auxiliary heads provide extra supervision → better backbone features.
Only the +16 head is used at inference.

Quick validation: 1 model baseline vs 1 model multi-anchor.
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
SEQ_LEN = 50
ANCHORS_f = ANCHORS.astype(np.float32)
HORIZONS = [4, 8, 12, 16]  # predict this many anchors ahead

data, learner = load_train()

# Standard split
rng = np.random.default_rng(42)
train_idx, cal_idx, test_idx = [], [], []
for lid in range(12):
    mask = np.where(learner == lid)[0]
    perm = rng.permutation(mask)
    n = len(perm); nt = int(n * 0.15)
    test_idx.extend(perm[:nt]); cal_idx.extend(perm[nt:2*nt]); train_idx.extend(perm[2*nt:])
train_idx, cal_idx, test_idx = map(np.array, [train_idx, cal_idx, test_idx])
print(f"Split: train={len(train_idx)} cal={len(cal_idx)} test={len(test_idx)}")


def build_examples_multi(curve_indices, multi_truncate=True):
    """Build examples with targets at multiple horizons (+4, +8, +12, +16)."""
    seqs, lids, n_obs_a, last_anc_a, last_vals = [], [], [], [], []
    targets = {h: [] for h in HORIZONS}  # delta targets per horizon
    brng = np.random.default_rng(99)

    for ci in curve_indices:
        curve = data[ci]; valid = np.where(~np.isnan(curve))[0]
        if len(valid) < 17: continue
        lid = int(learner[ci]); vals = curve[valid].astype(np.float32)
        all_eps = list(range(max(10, len(valid)-50), len(valid)-16+1)) if multi_truncate else [len(valid)-16]
        if multi_truncate and len(all_eps) > 20:
            all_eps = list(brng.choice(all_eps, 20, replace=False))
        for ep in all_eps:
            kept = valid[:ep]
            # Check that ALL horizons have valid targets
            last_anchor_idx = kept[-1]
            all_valid = True
            deltas = {}
            n = ep; raw = vals[max(0,n-SEQ_LEN):n]
            if len(raw) < SEQ_LEN:
                raw = np.concatenate([np.full(SEQ_LEN-len(raw), raw[0], np.float32), raw])
            last_val = float(raw[-1])

            for h in HORIZONS:
                ti = last_anchor_idx + h
                if ti >= 137 or np.isnan(curve[ti]):
                    all_valid = False; break
                deltas[h] = float(curve[ti]) - last_val

            if not all_valid:
                # Still include if at least +16 is valid (for backwards compat)
                ti16 = last_anchor_idx + 16
                if ti16 >= 137 or np.isnan(curve[ti16]):
                    continue
                # Fill missing horizons with NaN (will be masked in loss)
                for h in HORIZONS:
                    ti = last_anchor_idx + h
                    if ti >= 137 or np.isnan(curve[ti]):
                        deltas[h] = float('nan')
                    else:
                        deltas[h] = float(curve[ti]) - last_val

            seqs.append(raw); lids.append(lid)
            n_obs_a.append(min(n,50)/50.0)
            last_anc_a.append(float(ANCHORS_f[kept[-1]])/10000.0)
            last_vals.append(last_val)
            for h in HORIZONS:
                targets[h].append(deltas[h])

    seqs_a = np.stack(seqs).astype(np.float32)
    meta = np.column_stack([lids, n_obs_a, last_anc_a]).astype(np.float32)
    lv_a = np.array(last_vals, np.float32)
    # Stack targets: (N, len(HORIZONS))
    tgt_a = np.column_stack([np.array(targets[h], np.float32) for h in HORIZONS])
    return seqs_a, meta, lv_a, tgt_a


print("Building datasets...")
tb = time.time()
tr_s, tr_m, tr_lv, tr_tgt = build_examples_multi(train_idx, multi_truncate=True)
ca_s, ca_m, ca_lv, ca_tgt = build_examples_multi(cal_idx, multi_truncate=False)
te_s, te_m, te_lv, te_tgt = build_examples_multi(test_idx, multi_truncate=False)
print(f"  Train={len(tr_tgt)}, Cal={len(ca_tgt)}, Test={len(te_tgt)}  ({time.time()-tb:.1f}s)")

# Count valid targets per horizon
for i, h in enumerate(HORIZONS):
    tr_valid = np.sum(~np.isnan(tr_tgt[:, i]))
    print(f"  +{h:2d}: {tr_valid}/{len(tr_tgt)} valid ({100*tr_valid/len(tr_tgt):.1f}%)")

# GPU tensors
def to_gpu(*arrs): return [torch.from_numpy(a).to(DEVICE) for a in arrs]
tr_s_g, tr_m_g, tr_lv_g, tr_tgt_g = to_gpu(tr_s, tr_m, tr_lv, tr_tgt)
tr_l_g = tr_m_g[:,0].long()
ca_s_g, ca_m_g, ca_lv_g, ca_tgt_g = to_gpu(ca_s, ca_m, ca_lv, ca_tgt)
ca_l_g = ca_m_g[:,0].long()
te_s_g, te_m_g, te_lv_g, te_tgt_g = to_gpu(te_s, te_m, te_lv, te_tgt)
te_l_g = te_m_g[:,0].long()

# For evaluation: +16 target
ca_td16 = ca_tgt[:, 3]  # index 3 = +16
te_td16 = te_tgt[:, 3]
ca_yt_g = ca_lv_g + ca_tgt_g[:, 3]
te_yt_g = te_lv_g + te_tgt_g[:, 3]


# ── Models ───────────────────────────────────────────────────────────────
class ResBlock(nn.Module):
    def __init__(self, ch, k=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch),
        )
    def forward(self, x): return torch.relu(self.net(x) + x)


class CurveNetBaseline(nn.Module):
    """Original: single +16 output."""
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(12, 16)
        self.stem = nn.Sequential(nn.Conv1d(1, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU())
        self.body = nn.Sequential(ResBlock(64), ResBlock(64), ResBlock(64), ResBlock(64))
        self.pool = nn.AdaptiveAvgPool1d(8)
        self.head = nn.Sequential(
            nn.Linear(64*8+16+2, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.05),
            nn.Linear(128, 1),
        )
    def forward(self, seq, lid, meta):
        x = self.stem(seq.unsqueeze(1)); x = self.body(x); x = self.pool(x).flatten(1)
        return self.head(torch.cat([x, self.emb(lid), meta[:,1:]], 1)).squeeze(1)


class CurveNetMultiHorizon(nn.Module):
    """Multi-horizon: shared backbone, separate heads for +4/+8/+12/+16."""
    def __init__(self, n_horizons=4):
        super().__init__()
        self.emb = nn.Embedding(12, 16)
        self.stem = nn.Sequential(nn.Conv1d(1, 64, 5, padding=2), nn.BatchNorm1d(64), nn.ReLU())
        self.body = nn.Sequential(ResBlock(64), ResBlock(64), ResBlock(64), ResBlock(64))
        self.pool = nn.AdaptiveAvgPool1d(8)
        feat_dim = 64*8+16+2
        self.shared = nn.Sequential(
            nn.Linear(feat_dim, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.05),
        )
        # Separate final layer per horizon
        self.heads = nn.ModuleList([nn.Linear(128, 1) for _ in range(n_horizons)])

    def forward(self, seq, lid, meta):
        x = self.stem(seq.unsqueeze(1)); x = self.body(x); x = self.pool(x).flatten(1)
        feat = self.shared(torch.cat([x, self.emb(lid), meta[:,1:]], 1))
        return torch.cat([h(feat) for h in self.heads], dim=1)  # (B, n_horizons)

    def predict_h16(self, seq, lid, meta):
        """Predict only +16 (last head) for inference."""
        x = self.stem(seq.unsqueeze(1)); x = self.body(x); x = self.pool(x).flatten(1)
        feat = self.shared(torch.cat([x, self.emb(lid), meta[:,1:]], 1))
        return self.heads[-1](feat).squeeze(1)  # (B,)


# ── Training ─────────────────────────────────────────────────────────────
def train_baseline(seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    mdl = CurveNetBaseline().to(DEVICE)
    # Use only +16 targets
    dl = DataLoader(TensorDataset(tr_s_g, tr_l_g, tr_m_g, tr_tgt_g[:, 3]),
                    batch_size=8192, shuffle=True, drop_last=False,
                    generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, epochs=40,
                                              steps_per_epoch=len(dl), pct_start=0.1)
    scaler = torch.amp.GradScaler()
    best_mae = 999; best_st = None; no_imp = 0

    for epoch in range(40):
        mdl.train()
        for sb, lb, mb, td_b in dl:
            with torch.amp.autocast(device_type="cuda"):
                pred = mdl(sb, lb, mb)
                loss = nn.functional.huber_loss(pred, td_b, delta=0.03)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step()

        mdl.eval()
        with torch.no_grad():
            mae = torch.abs(ca_lv_g + mdl(ca_s_g, ca_l_g, ca_m_g) - ca_yt_g).mean().item()
        if mae < best_mae:
            best_mae = mae; best_st = {k: v.clone() for k, v in mdl.state_dict().items()}; no_imp = 0
        else:
            no_imp += 1
        if no_imp >= 8: break

    mdl.load_state_dict(best_st)
    return mdl, best_mae


def train_multi_horizon(seed=0, aux_weight=0.3):
    torch.manual_seed(seed); np.random.seed(seed)
    mdl = CurveNetMultiHorizon(n_horizons=len(HORIZONS)).to(DEVICE)
    dl = DataLoader(TensorDataset(tr_s_g, tr_l_g, tr_m_g, tr_tgt_g),
                    batch_size=8192, shuffle=True, drop_last=False,
                    generator=torch.Generator().manual_seed(seed))
    opt = torch.optim.AdamW(mdl.parameters(), lr=1e-3, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, epochs=40,
                                              steps_per_epoch=len(dl), pct_start=0.1)
    scaler = torch.amp.GradScaler()
    best_mae = 999; best_st = None; no_imp = 0

    for epoch in range(40):
        mdl.train()
        for sb, lb, mb, tgt_b in dl:
            with torch.amp.autocast(device_type="cuda"):
                preds = mdl(sb, lb, mb)  # (B, 4)
                # Primary loss: +16 (index 3)
                loss_primary = nn.functional.huber_loss(preds[:, 3], tgt_b[:, 3], delta=0.03)
                # Auxiliary losses: +4, +8, +12 (mask NaN targets)
                loss_aux = torch.tensor(0.0, device=DEVICE)
                n_aux = 0
                for i in range(3):  # horizons 0,1,2 = +4,+8,+12
                    valid = ~torch.isnan(tgt_b[:, i])
                    if valid.sum() > 0:
                        loss_aux = loss_aux + nn.functional.huber_loss(
                            preds[valid, i], tgt_b[valid, i], delta=0.03)
                        n_aux += 1
                if n_aux > 0:
                    loss_aux = loss_aux / n_aux
                loss = loss_primary + aux_weight * loss_aux

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step()

        mdl.eval()
        with torch.no_grad():
            mae = torch.abs(ca_lv_g + mdl.predict_h16(ca_s_g, ca_l_g, ca_m_g) - ca_yt_g).mean().item()
        if mae < best_mae:
            best_mae = mae; best_st = {k: v.clone() for k, v in mdl.state_dict().items()}; no_imp = 0
        else:
            no_imp += 1
        if no_imp >= 8: break

    mdl.load_state_dict(best_st)
    return mdl, best_mae


# ── Evaluate ─────────────────────────────────────────────────────────────
def evaluate(name, mu_pred):
    mae = torch.abs(mu_pred - te_yt_g).mean().item()
    best_s, best_nll = 0.011, 999
    for s_int in range(5, 30):
        s = s_int / 1000.0
        pmfs = truncnorm_pmf_batch(mu_pred, torch.full_like(mu_pred, s))
        nll, _, _ = compute_nll(pmfs, te_yt_g)
        if nll < best_nll: best_nll = nll; best_s = s
    pmfs = truncnorm_pmf_batch(mu_pred, torch.full_like(mu_pred, best_s))
    _, mean_nll, _ = compute_nll(pmfs, te_yt_g)
    print(f"  {name:35s}  MAE={mae:.4f}  σ={best_s:.3f}  median_NLL={best_nll:.3f}  mean_NLL={mean_nll:.3f}")
    return best_nll


# ═══════════════════════════════════════════════════════════════════════════
print("\n" + "="*60)
print("BASELINE: Single-head (+16 only)")
print("="*60)
ts = time.time()
mdl_base, base_mae = train_baseline(seed=0)
print(f"Trained in {time.time()-ts:.0f}s")
mdl_base.eval()
with torch.no_grad():
    te_mu_base = te_lv_g + mdl_base(te_s_g, te_l_g, te_m_g)
nll_base = evaluate("Baseline (single head)", te_mu_base)

print("\n" + "="*60)
print("MULTI-HORIZON: Auxiliary +4/+8/+12 heads")
print("="*60)

# Try different auxiliary weights
for aw in [0.1, 0.3, 0.5, 1.0]:
    ts = time.time()
    print(f"\n--- aux_weight={aw} ---")
    mdl_mh, mh_mae = train_multi_horizon(seed=0, aux_weight=aw)
    print(f"Trained in {time.time()-ts:.0f}s")
    mdl_mh.eval()
    with torch.no_grad():
        te_mu_mh = te_lv_g + mdl_mh.predict_h16(te_s_g, te_l_g, te_m_g)
    nll_mh = evaluate(f"Multi-horizon (aux_w={aw})", te_mu_mh)
    delta = nll_mh - nll_base
    print(f"  vs baseline: {delta:+.3f} {'BETTER!' if delta < 0 else ''}")

    # Also check auxiliary head accuracy
    with torch.no_grad():
        preds_all = mdl_mh(te_s_g, te_l_g, te_m_g)
        for i, h in enumerate(HORIZONS):
            valid = ~torch.isnan(te_tgt_g[:, i])
            if valid.sum() > 0:
                mae_h = torch.abs(preds_all[valid, i] - te_tgt_g[valid, i]).mean().item()
                print(f"    +{h:2d} MAE: {mae_h:.4f} ({valid.sum().item()} samples)")

print(f"\nTotal time: {time.time()-t0:.1f}s")
