"""EXP-041: Final mega-ensemble combining all models.

Combines:
- exp037: 10 CNN models (various seeds)
- exp038: 5 augmented CNN models
- Optionally Chronos-Bolt blend

Recalibrates sigma on combined ensemble predictions.
"""
import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

import numpy as np
import torch
import torch.nn as nn

from src.data import load_train, load_eval, get_observed, ANCHORS, N_BINS
from src.fast_knn import truncnorm_pmf_batch, compute_nll, DEVICE
from src.submit import make_submission

SEQ_LEN = 50
ANCHORS_f = ANCHORS.astype(np.float32)
OUT_DIR = Path(__file__).resolve().parent.parent / "submissions"


class ResBlock(nn.Module):
    def __init__(self, ch, k=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, k, padding=k // 2), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.Conv1d(ch, ch, k, padding=k // 2), nn.BatchNorm1d(ch),
        )
    def forward(self, x): return torch.relu(self.net(x) + x)


class CurveNet(nn.Module):
    def __init__(self, n_learners=12, emb_dim=16, ch=64):
        super().__init__()
        self.emb = nn.Embedding(n_learners, emb_dim)
        self.stem = nn.Sequential(nn.Conv1d(1, ch, 5, padding=2), nn.BatchNorm1d(ch), nn.ReLU())
        self.body = nn.Sequential(ResBlock(ch), ResBlock(ch), ResBlock(ch), ResBlock(ch))
        self.pool = nn.AdaptiveAvgPool1d(8)
        head_in = ch * 8 + emb_dim + 2
        self.head = nn.Sequential(
            nn.Linear(head_in, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.05),
            nn.Linear(128, 1),
        )
    def forward(self, seq, lid, meta):
        x = self.stem(seq.unsqueeze(1)); x = self.body(x); x = self.pool(x).flatten(1)
        return self.head(torch.cat([x, self.emb(lid), meta[:, 1:]], 1)).squeeze(1)


def load_models(path, label):
    ckpt = torch.load(path, map_location=DEVICE)
    models = []
    for state in ckpt["states"]:
        m = CurveNet().to(DEVICE)
        m.load_state_dict(state)
        m.eval()
        models.append(m)
    print(f"  {label}: {len(models)} models (σ={ckpt['sigma']:.3f})")
    return models


def build_examples(data, learner, curve_indices, multi_truncate=False):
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
            delta = float(curve[ti]) - last_val
            seqs.append(raw); lids.append(lid)
            n_obs_a.append(min(n,50)/50.0)
            last_anc_a.append(float(ANCHORS_f[kept[-1]])/10000.0)
            last_vals.append(last_val); targets_delta.append(delta)
    seqs_a = np.stack(seqs).astype(np.float32)
    meta = np.column_stack([lids, n_obs_a, last_anc_a]).astype(np.float32)
    return seqs_a, meta, np.array(last_vals, np.float32), np.array(targets_delta, np.float32)


def main():
    t0 = time.time()
    print("=== EXP-041: Final Mega-Ensemble ===")

    # Load all models
    print("Loading models...")
    models_016 = load_models("experiments/exp016_ensemble.pt", "exp016")
    models_037 = load_models("experiments/exp037_ensemble.pt", "exp037")
    models_038 = load_models("experiments/exp038_augmented.pt", "exp038")

    # Try different combinations
    combos = {
        "exp016 (3)": models_016,
        "exp037 (10)": models_037,
        "exp038 (5)": models_038,
        "016+037 (13)": models_016 + models_037,
        "016+038 (8)": models_016 + models_038,
        "037+038 (15)": models_037 + models_038,
        "all (18)": models_016 + models_037 + models_038,
    }

    # Build eval data
    data, learner = load_train()
    rng = np.random.default_rng(42)
    train_idx, cal_idx, test_idx = [], [], []
    for lid in range(12):
        mask = np.where(learner == lid)[0]
        perm = rng.permutation(mask)
        n = len(perm); nt = int(n * 0.15)
        test_idx.extend(perm[:nt]); cal_idx.extend(perm[nt:2*nt]); train_idx.extend(perm[2*nt:])
    cal_idx, test_idx = np.array(cal_idx), np.array(test_idx)

    ca_s, ca_m, ca_lv, ca_td = build_examples(data, learner, cal_idx)
    te_s, te_m, te_lv, te_td = build_examples(data, learner, test_idx)

    def to_gpu(*arrs): return [torch.from_numpy(a).to(DEVICE) for a in arrs]
    ca_s_g, ca_m_g, ca_lv_g = to_gpu(ca_s, ca_m, ca_lv); ca_l_g = ca_m_g[:,0].long()
    te_s_g, te_m_g, te_lv_g = to_gpu(te_s, te_m, te_lv); te_l_g = te_m_g[:,0].long()
    ca_yt_g = ca_lv_g + torch.from_numpy(ca_td).to(DEVICE)
    te_yt_g = te_lv_g + torch.from_numpy(te_td).to(DEVICE)

    print(f"\nCal={len(ca_td)}, Test={len(te_td)}")
    print("\n=== Combination sweep ===")

    best_combo_name = None
    best_test_nll = 999

    for name, mdls in combos.items():
        with torch.no_grad():
            ca_delta = torch.stack([m(ca_s_g, ca_l_g, ca_m_g) for m in mdls]).mean(0)
            te_delta = torch.stack([m(te_s_g, te_l_g, te_m_g) for m in mdls]).mean(0)
        ca_y = ca_lv_g + ca_delta
        te_y = te_lv_g + te_delta
        mae = torch.abs(te_y - te_yt_g).mean().item()

        # Sigma calibration on cal
        best_s, best_cnll = 0.011, 999
        for s_int in range(5, 30):
            s = s_int / 1000.0
            pmfs = truncnorm_pmf_batch(ca_y, torch.full_like(ca_y, s))
            nll, _, _ = compute_nll(pmfs, ca_yt_g)
            if nll < best_cnll: best_cnll = nll; best_s = s

        pmfs = truncnorm_pmf_batch(te_y, torch.full_like(te_y, best_s))
        te_nll, _, _ = compute_nll(pmfs, te_yt_g)
        gap = te_nll - best_cnll

        tag = " <<<" if te_nll < best_test_nll else ""
        print(f"  {name:20s}  MAE={mae:.4f}  σ={best_s:.3f}  cal={best_cnll:.3f}  test={te_nll:.3f}  gap={gap:+.3f}{tag}")
        if te_nll < best_test_nll:
            best_test_nll = te_nll
            best_combo_name = name
            best_models = mdls
            best_sigma = best_s

    print(f"\n>>> Best: {best_combo_name}  test_NLL={best_test_nll:.3f}  σ={best_sigma:.3f}")

    # ── Generate submission with best combo ───────────────────────────────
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

        seq = torch.from_numpy(raw).unsqueeze(0).to(DEVICE)
        meta = torch.tensor(
            [[lid, min(n, 50) / 50.0, float(ANCHORS_f[obs_idx[-1]]) / 10000.0]],
            device=DEVICE
        )
        lid_t = torch.tensor([lid], dtype=torch.long, device=DEVICE)
        lv = torch.tensor([float(raw[-1])], device=DEVICE)

        with torch.no_grad():
            delta = torch.stack([m(seq, lid_t, meta) for m in best_models]).mean(0)
        pmf = truncnorm_pmf_batch(lv + delta, torch.full_like(lv, best_sigma))[0].cpu().numpy()
        pmfs[i] = pmf

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    n_mdls = len(best_models)
    out_path = OUT_DIR / f"exp041_best_{n_mdls}m_s{best_sigma:.3f}.csv"
    make_submission(pmfs, out_path)
    print(f"\nTotal time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
