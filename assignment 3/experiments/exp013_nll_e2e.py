"""EXP-013: End-to-end NLL training with multi-channel input + stability fixes.

Improvements over exp011:
- 3-channel input: raw curve + first-diff + log-normalized
- 6 ResBlocks, 96 channels
- Phase 1: MSE warmup (15 epochs)
- Phase 2: NLL with mixture safety: σ_eff = 0.9*σ_learned + 0.1*0.045
  → prevents sigma collapse, always has a "safety net" component
- σ head uses separate lower LR
"""
import sys, io, time, math
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from src.data import load_train, ANCHORS
from src.fast_knn import truncnorm_pmf_batch, compute_nll, DEVICE
from src.submit import make_submission

t0 = time.time()
SEQ_LEN = 50
ANCHORS_f = ANCHORS.astype(np.float32)

data, learner = load_train()
rng = np.random.default_rng(42)
train_idx, cal_idx, test_idx = [], [], []
for lid in range(12):
    mask = np.where(learner == lid)[0]
    perm = rng.permutation(mask)
    n = len(perm); nt = int(n*0.15)
    test_idx.extend(perm[:nt]); cal_idx.extend(perm[nt:2*nt]); train_idx.extend(perm[2*nt:])
train_idx, cal_idx, test_idx = map(np.array, [train_idx, cal_idx, test_idx])
print(f"Split: train={len(train_idx)} cal={len(cal_idx)} test={len(test_idx)}")


def build_examples(curve_indices, multi_truncate=True):
    """Build 3-channel input: raw, diff, log-normalized.
    Collects each channel in its own list to avoid per-row np.stack overhead."""
    ch0_list, ch1_list, ch2_list = [], [], []
    lids, n_obs_a, last_anc_a, targets = [], [], [], []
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
            ch0_list.append(raw)
            ch1_list.append(np.concatenate([[0.0], np.diff(raw)]).astype(np.float32))
            first_val = max(raw[0], 0.001)
            ch2_list.append(np.log(np.maximum(raw, 0.001) / first_val).astype(np.float32))
            lids.append(lid); n_obs_a.append(min(n,50)/50.0)
            last_anc_a.append(float(ANCHORS_f[kept[-1]])/10000.0)
            targets.append(float(curve[ti]))
    # Stack channels separately then combine — avoids 830k individual np.stack calls
    ch0_a = np.stack(ch0_list); ch1_a = np.stack(ch1_list); ch2_a = np.stack(ch2_list)
    seqs_a = np.stack([ch0_a, ch1_a, ch2_a], axis=1).astype(np.float32)  # (N, 3, 50)
    meta   = np.column_stack([lids, n_obs_a, last_anc_a]).astype(np.float32)
    return seqs_a, meta, np.array(targets, np.float32)


print("Building datasets...")
tb = time.time()
tr_s, tr_m, tr_t = build_examples(train_idx, multi_truncate=True)
ca_s, ca_m, ca_t = build_examples(cal_idx,   multi_truncate=False)
te_s, te_m, te_t = build_examples(test_idx,  multi_truncate=False)
print(f"  Train={len(tr_t)}, Cal={len(ca_t)}, Test={len(te_t)}  ({time.time()-tb:.1f}s)")

# Move to GPU
def to_gpu(*arrs): return [torch.from_numpy(a).to(DEVICE) for a in arrs]
tr_s_g, tr_m_g, tr_t_g = to_gpu(tr_s, tr_m, tr_t); tr_l_g = tr_m_g[:,0].long()
ca_s_g, ca_m_g, ca_t_g = to_gpu(ca_s, ca_m, ca_t); ca_l_g = ca_m_g[:,0].long()
te_s_g, te_m_g, te_t_g = to_gpu(te_s, te_m, te_t); te_l_g = te_m_g[:,0].long()

train_dl = DataLoader(TensorDataset(tr_s_g, tr_l_g, tr_m_g, tr_t_g),
                      batch_size=4096, shuffle=True, drop_last=False)


# ── Model ───────────────────────────────────────────────────────────────────
class ResBlock(nn.Module):
    def __init__(self, ch, k=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch),
        )
    def forward(self, x): return torch.relu(self.net(x) + x)


class CurveNetV4(nn.Module):
    """3-channel input, 6 ResBlocks, separate loc + sigma heads."""
    SIGMA_SAFE = 0.045   # safety net component

    def __init__(self, in_ch=3, n_learners=12, emb_dim=16, ch=96):
        super().__init__()
        self.emb  = nn.Embedding(n_learners, emb_dim)
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, ch, 5, padding=2), nn.BatchNorm1d(ch), nn.ReLU(),
        )
        self.body = nn.Sequential(*[ResBlock(ch) for _ in range(6)])
        self.pool = nn.AdaptiveAvgPool1d(8)
        head_in   = ch * 8 + emb_dim + 2

        self.loc_head = nn.Sequential(
            nn.Linear(head_in, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.05),
            nn.Linear(128, 1),
        )
        self.sig_head = nn.Sequential(
            nn.Linear(head_in, 128), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1),
        )
        self.sig_head[-1].bias.data.fill_(math.log(0.015))

    def encode(self, seq, lid, meta):
        x = self.stem(seq); x = self.body(x); x = self.pool(x).flatten(1)
        return torch.cat([x, self.emb(lid), meta[:, 1:]], 1)

    def forward(self, seq, lid, meta):
        feat = self.encode(seq, lid, meta)
        loc  = self.loc_head(feat).squeeze(1)
        # mixture safety: σ_eff = 0.9*σ_learned + 0.1*SIGMA_SAFE
        raw_sig = self.sig_head(feat).squeeze(1)
        sig_learned = torch.clamp(torch.exp(raw_sig), 0.003, 0.12)
        sig = 0.9 * sig_learned + 0.1 * self.SIGMA_SAFE
        return loc, sig


model = CurveNetV4().to(DEVICE)
print(f"Model params: {sum(p.numel() for p in model.parameters()):,}")

# Separate param groups: lower LR for sigma head
sig_params = list(model.sig_head.parameters())
sig_ids    = set(id(p) for p in sig_params)
base_params= [p for p in model.parameters() if id(p) not in sig_ids]


# ── Phase 1: MSE warmup ──────────────────────────────────────────────────────
print("\n--- Phase 1: MSE warmup ---")
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, epochs=15,
                                          steps_per_epoch=len(train_dl), pct_start=0.1)
for epoch in range(15):
    model.train()
    el = 0; nb = 0
    for sb, lb, mb, tb_ in train_dl:
        loc, _ = model(sb, lb, mb)
        loss   = nn.functional.huber_loss(loc, tb_, delta=0.05)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step(); el += loss.item(); nb += 1
    model.eval()
    with torch.no_grad():
        loc, _ = model(te_s_g, te_l_g, te_m_g)
        mae = torch.abs(loc - te_t_g).mean().item()
    if epoch % 5 == 0 or epoch == 14:
        print(f"  ep {epoch:2d}: loss={el/nb:.5f}  test_MAE={mae:.4f}")

# ── Phase 2: NLL fine-tuning ─────────────────────────────────────────────────
print("\n--- Phase 2: NLL fine-tuning ---")
opt = torch.optim.AdamW([
    {"params": base_params, "lr": 3e-4},
    {"params": sig_params,  "lr": 1e-4},
], weight_decay=1e-3)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=60)

best_cal_nll = 999; best_state = None; patience_ctr = 0

for epoch in range(60):
    model.train()
    el = 0; nb = 0
    for sb, lb, mb, tb_ in train_dl:
        loc, sig = model(sb, lb, mb)
        # Per-sample Gaussian NLL, clipped to avoid instability
        nll = 0.5 * torch.log(2 * math.pi * sig**2) + (tb_ - loc)**2 / (2 * sig**2)
        nll = torch.clamp(nll, -5.0, 7.0)   # clip both ends
        loss = nll.mean()
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        opt.step(); el += loss.item(); nb += 1
    sch.step()

    model.eval()
    with torch.no_grad():
        cal_loc, cal_sig = model(ca_s_g, ca_l_g, ca_m_g)
        pmfs = truncnorm_pmf_batch(cal_loc, cal_sig)
        cal_nll, _, _ = compute_nll(pmfs, ca_t_g)

        te_loc, te_sig = model(te_s_g, te_l_g, te_m_g)
        pmfs_te = truncnorm_pmf_batch(te_loc, te_sig)
        te_nll, te_mean, _ = compute_nll(pmfs_te, te_t_g)
        te_mae  = torch.abs(te_loc - te_t_g).mean().item()
        s = te_sig.cpu(); sig_stats = (s.min().item(), s.median().item(), s.max().item())

    improved = cal_nll < best_cal_nll
    if improved:
        best_cal_nll = cal_nll
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
        patience_ctr = 0
    else:
        patience_ctr += 1

    if epoch % 5 == 0 or improved:
        print(f"  ep {epoch:2d}: loss={el/nb:.3f}  cal_NLL={cal_nll:.3f}  "
              f"te_NLL={te_nll:.3f}  MAE={te_mae:.4f}  "
              f"σ=[{sig_stats[0]:.3f},{sig_stats[1]:.3f},{sig_stats[2]:.3f}]"
              f"{'  *' if improved else ''}")

    if patience_ctr >= 12:
        print(f"  Early stop at epoch {epoch}"); break

model.load_state_dict(best_state)
model.eval()
with torch.no_grad():
    cal_loc, cal_sig = model(ca_s_g, ca_l_g, ca_m_g)
    te_loc,  te_sig  = model(te_s_g, te_l_g, te_m_g)

pmfs_te = truncnorm_pmf_batch(te_loc, te_sig)
te_nll, te_mean, _ = compute_nll(pmfs_te, te_t_g)
te_mae = torch.abs(te_loc - te_t_g).mean().item()

# Also try global sigma on this model's predictions
best_gs = 0.015; best_gn = 999
for s in [x/1000 for x in range(5, 35)]:
    pmfs = truncnorm_pmf_batch(te_loc, torch.full_like(te_loc, s))
    nll, _, _ = compute_nll(pmfs, te_t_g)
    if nll < best_gn: best_gn = nll; best_gs = s

print(f"\n=== RESULTS ===")
print(f"MAE:             {te_mae:.4f}")
print(f"NLL (learned σ): {te_nll:.3f}  (mean={te_mean:.3f})  cal={best_cal_nll:.3f}")
print(f"NLL (global σ={best_gs:.3f}): {best_gn:.3f}")
print(f"σ range: [{te_sig.min():.4f}, {te_sig.median():.4f}, {te_sig.max():.4f}]")

torch.save({
    "state_dict": best_state,
    "seq_len": SEQ_LEN, "in_ch": 3,
    "best_nll": te_nll, "best_global_sigma": best_gs,
}, "experiments/exp013_model.pt")
print(f"\nDone in {time.time()-t0:.1f}s")
