"""EXP-017: Cross-ensemble of exp011 (absolute) + exp016 (delta).

No new training — just combine the two best models' predictions.
Different objectives may complement: exp011 sees global shape, exp016 sees local trend.
Grid-search weight + per-learner sigma on cal set.
"""
import sys, math
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from src.data import load_train, load_eval, get_observed, ANCHORS
from src.fast_knn import truncnorm_pmf_batch, compute_nll, DEVICE
from src.submit import make_submission

SEQ_LEN = 50
ANCHORS_f = ANCHORS.astype(np.float32)

# ── Architectures ─────────────────────────────────────────────────────────────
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


# ── Load models ────────────────────────────────────────────────────────────────
ck11 = torch.load("experiments/exp011_model.pt", map_location=DEVICE)
m11  = CurveNet().to(DEVICE); m11.load_state_dict(ck11["state_dict"]); m11.eval()

ck16 = torch.load("experiments/exp016_ensemble.pt", map_location=DEVICE)
m16s = []
for st in ck16["states"]:
    m = CurveNet().to(DEVICE); m.load_state_dict(st); m.eval(); m16s.append(m)
print(f"Loaded exp011 + {len(m16s)} exp016 models")


# ── Data ───────────────────────────────────────────────────────────────────────
data, learner = load_train()
rng = np.random.default_rng(42)
train_idx, cal_idx, test_idx = [], [], []
for lid in range(12):
    mask = np.where(learner == lid)[0]
    perm = rng.permutation(mask)
    n = len(perm); nt = int(n * 0.15)
    test_idx.extend(perm[:nt]); cal_idx.extend(perm[nt:2*nt]); train_idx.extend(perm[2*nt:])
cal_idx, test_idx = np.array(cal_idx), np.array(test_idx)

def make_inputs(curve_indices):
    seqs, metas, lv_list, yt_list = [], [], [], []
    for ci in curve_indices:
        curve = data[ci]; valid = np.where(~np.isnan(curve))[0]
        if len(valid) < 17: continue
        lid = int(learner[ci]); vals = curve[valid].astype(np.float32)
        kept = valid[:-16]; ti = kept[-1]+16
        if ti >= 137 or np.isnan(curve[ti]): continue
        n = len(kept); raw = vals[:n]
        raw = raw[-SEQ_LEN:] if n >= SEQ_LEN else np.concatenate([np.full(SEQ_LEN-n, raw[0], np.float32), raw])
        seqs.append(raw); metas.append([lid, min(n,50)/50.0, float(ANCHORS_f[kept[-1]])/10000.0])
        lv_list.append(float(raw[-1])); yt_list.append(float(curve[ti]))
    seqs_t = torch.from_numpy(np.stack(seqs)).to(DEVICE)
    meta_t = torch.from_numpy(np.array(metas, np.float32)).to(DEVICE)
    lv_t   = torch.tensor(lv_list, dtype=torch.float32, device=DEVICE)
    yt_t   = torch.tensor(yt_list, dtype=torch.float32, device=DEVICE)
    lids_t = meta_t[:,0].long()
    return seqs_t, meta_t, lids_t, lv_t, yt_t

print("Building cal/test inputs...")
ca_seq, ca_meta, ca_lid, ca_lv, ca_yt = make_inputs(cal_idx)
te_seq, te_meta, te_lid, te_lv, te_yt = make_inputs(test_idx)
ca_lids_np = ca_meta[:,0].cpu().numpy().astype(int)
te_lids_np = te_meta[:,0].cpu().numpy().astype(int)


# ── Predictions ────────────────────────────────────────────────────────────────
with torch.no_grad():
    # exp011: predicts absolute y
    ca_p11 = m11(ca_seq, ca_lid, ca_meta)
    te_p11 = m11(te_seq, te_lid, te_meta)
    # exp016 ensemble: predicts delta → add last_val
    ca_p16 = ca_lv + torch.stack([m(ca_seq, ca_lid, ca_meta) for m in m16s]).mean(0)
    te_p16 = te_lv + torch.stack([m(te_seq, te_lid, te_meta) for m in m16s]).mean(0)

ca_mae11 = torch.abs(ca_p11 - ca_yt).mean().item()
ca_mae16 = torch.abs(ca_p16 - ca_yt).mean().item()
te_mae11 = torch.abs(te_p11 - te_yt).mean().item()
te_mae16 = torch.abs(te_p16 - te_yt).mean().item()
print(f"Cal MAE  — exp011:{ca_mae11:.4f}  exp016:{ca_mae16:.4f}")
print(f"Test MAE — exp011:{te_mae11:.4f}  exp016:{te_mae16:.4f}")


# ── Grid search: blending weight ──────────────────────────────────────────────
print("\n--- Weight grid search ---")
best_w = 0.5; best_nll = 999; best_sigma = 0.011
for w16 in [i/10 for i in range(0, 11)]:
    w11 = 1.0 - w16
    ca_blend = w11 * ca_p11 + w16 * ca_p16
    for s in [x/1000 for x in range(6, 30)]:
        pmfs = truncnorm_pmf_batch(ca_blend, torch.full_like(ca_blend, s))
        nll, _, _ = compute_nll(pmfs, ca_yt)
        if nll < best_nll: best_nll = nll; best_w = w16; best_sigma = s

print(f"Best w16={best_w:.1f}  sigma={best_sigma:.3f}  cal_NLL={best_nll:.3f}")
te_blend = (1-best_w)*te_p11 + best_w*te_p16
te_mae_blend = torch.abs(te_blend - te_yt).mean().item()
pmfs = truncnorm_pmf_batch(te_blend, torch.full_like(te_blend, best_sigma))
te_nll, te_mean, _ = compute_nll(pmfs, te_yt)
print(f"Test NLL={te_nll:.3f}  MAE={te_mae_blend:.4f}  gap={te_nll-best_nll:+.3f}")


# ── Per-learner sigma calibration on blend ────────────────────────────────────
print("\n--- Per-learner sigma (blend) ---")
ca_blend_final = (1-best_w)*ca_p11 + best_w*ca_p16
learner_sigma = {}
for lid in range(12):
    idx = torch.where(torch.from_numpy(ca_lids_np == lid).to(DEVICE))[0]
    if len(idx) == 0: learner_sigma[lid] = best_sigma; continue
    lp, lt = ca_blend_final[idx], ca_yt[idx]
    bs, bn = best_sigma, 999
    for s in [x/1000 for x in range(6, 30)]:
        pmfs = truncnorm_pmf_batch(lp, torch.full_like(lp, s))
        nll, _, _ = compute_nll(pmfs, lt)
        if nll < bn: bn = nll; bs = s
    learner_sigma[lid] = bs
    print(f"  Learner {lid:2d}: sigma={bs:.3f}")

te_sigma_pl = torch.full_like(te_blend, best_sigma)
for lid in range(12):
    idx = torch.where(torch.from_numpy(te_lids_np == lid).to(DEVICE))[0]
    te_sigma_pl[idx] = learner_sigma[lid]
pmfs_pl = truncnorm_pmf_batch(te_blend, te_sigma_pl)
te_nll_pl, te_mean_pl, _ = compute_nll(pmfs_pl, te_yt)
print(f"\nTest NLL (per-learner sigma): {te_nll_pl:.3f}")

# ── Summary ───────────────────────────────────────────────────────────────────
print(f"\n=== RESULTS ===")
print(f"exp011 only:  cal_NLL=? test_NLL=?  (ref: Kaggle 3.895)")
print(f"exp016 only:  cal_NLL=? test_NLL=?  (ref: Kaggle 3.837)")
print(f"Blend w16={best_w:.1f}: cal_NLL={best_nll:.3f}  test_NLL={te_nll:.3f}")
print(f"+ per-learner sigma:     test_NLL={te_nll_pl:.3f}")

# Save best predictions and config
torch.save({
    "w11": 1-best_w, "w16": best_w,
    "sigma": best_sigma, "learner_sigma": learner_sigma,
    "seq_len": SEQ_LEN,
}, "experiments/exp017_config.pt")
print("Done.")
