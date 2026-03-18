"""EXP-039: LCPFN Native PMF Ensemble.

Instead of converting LCPFN output → mean → Gaussian (exp020),
extract the native BarDistribution PMF which captures asymmetric/multi-modal shapes.

Steps:
1. Get raw softmax(logits) from LCPFN — 1000 non-uniform bins
2. Extract BarDistribution bin edges from model criterion
3. Remap to our 1000 uniform [0,1] bins via CDF interpolation
4. Flip for accuracy→error conversion
5. Geometric mean ensemble with CNN
"""
import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

import numpy as np
import torch
import torch.nn as nn
import lcpfn

from src.data import load_train, load_eval, get_observed, ANCHORS, N_BINS
from src.fast_knn import truncnorm_pmf_batch, compute_nll, DEVICE

SEQ_LEN = 50
ANCHORS_f = ANCHORS.astype(np.float32)
LOG_ANCHORS = np.log1p(ANCHORS).astype(np.float32)
OUT_DIR = Path(__file__).resolve().parent.parent / "submissions"


# ── CNN architecture (EXP-016) ─────────────────────────────────────────────
class ResBlock(nn.Module):
    def __init__(self, ch, k=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, k, padding=k // 2), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.Conv1d(ch, ch, k, padding=k // 2), nn.BatchNorm1d(ch),
        )

    def forward(self, x):
        return torch.relu(self.net(x) + x)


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
        x = self.stem(seq.unsqueeze(1))
        x = self.body(x)
        x = self.pool(x).flatten(1)
        return self.head(torch.cat([x, self.emb(lid), meta[:, 1:]], 1)).squeeze(1)


def remap_lcpfn_pmf_to_uniform(lcpfn_pmf_np, lcpfn_borders_np):
    """Remap LCPFN's non-uniform PMF to our 1000 uniform [0,1] bins.

    Strategy: build CDF at LCPFN borders, interpolate at our uniform edges, diff → PMF.
    Since LCPFN predicts accuracy (increasing curves), we flip at the end for error rate.
    """
    # Build CDF at LCPFN borders
    lcpfn_cdf = np.concatenate([[0.0], np.cumsum(lcpfn_pmf_np)])  # shape (1001,)

    # Our uniform bin edges in [0, 1]
    uniform_edges = np.linspace(0.0, 1.0, N_BINS + 1)  # shape (1001,)

    # Interpolate CDF at our uniform edges
    # lcpfn_borders go from ~-1.197 to ~2.947, our edges are in [0, 1]
    uniform_cdf = np.interp(uniform_edges, lcpfn_borders_np, lcpfn_cdf)

    # Diff CDF → PMF
    pmf = np.diff(uniform_cdf)
    pmf = np.clip(pmf, 1e-10, None)
    pmf /= pmf.sum()

    # Flip: accuracy bin i → error-rate bin (999-i)
    pmf = pmf[::-1].copy()
    return pmf


def predict_lcpfn_native(lcpfn_model, lcpfn_borders_np, obs_idx, obs_vals, target_idx):
    """Get native LCPFN PMF remapped to our uniform error-rate bins."""
    # Convert error rate → accuracy (LCPFN trained on increasing curves)
    acc = np.clip(1.0 - obs_vals, 1e-6, 1.0 - 1e-6).astype(np.float32)

    x_tr = torch.from_numpy(
        (LOG_ANCHORS[obs_idx] / LOG_ANCHORS[136]).reshape(-1, 1)
    ).to(DEVICE)
    y_tr = torch.from_numpy(acc.reshape(-1, 1)).to(DEVICE)
    x_te = torch.tensor(
        [[LOG_ANCHORS[target_idx] / LOG_ANCHORS[136]]],
        dtype=torch.float32, device=DEVICE
    )

    with torch.no_grad():
        logits = lcpfn_model(x_train=x_tr, y_train=y_tr, x_test=x_te)
    lcpfn_pmf = torch.softmax(logits.squeeze(), dim=-1).cpu().numpy()

    return remap_lcpfn_pmf_to_uniform(lcpfn_pmf, lcpfn_borders_np)


def main():
    t0 = time.time()
    print("=== EXP-039: LCPFN Native PMF Ensemble ===")
    print(f"Device: {DEVICE}")

    # ── Load CNN ensemble ─────────────────────────────────────────────────
    ckpt = torch.load("experiments/exp016_ensemble.pt", map_location=DEVICE)
    sigma = ckpt["sigma"]
    cnn_models = []
    for state in ckpt["states"]:
        m = CurveNet().to(DEVICE)
        m.load_state_dict(state)
        m.eval()
        cnn_models.append(m)
    print(f"CNN: {len(cnn_models)} models, σ={sigma:.3f}")

    # ── Load LCPFN ────────────────────────────────────────────────────────
    print("Loading LCPFN model...")
    lcpfn_model = lcpfn.LCPFN("EMSIZE512_NLAYERS12_NBUCKETS1000")
    lcpfn_model.model = lcpfn_model.model.to(DEVICE)
    lcpfn_model.model.eval()

    # Extract BarDistribution borders
    criterion = lcpfn_model.model.criterion
    lcpfn_borders = criterion.borders.cpu().numpy()  # shape (1001,)
    print(f"LCPFN borders: [{lcpfn_borders[0]:.4f}, {lcpfn_borders[-1]:.4f}], {len(lcpfn_borders)} edges")
    print("LCPFN loaded")

    # ── Local evaluation on train split ───────────────────────────────────
    print("\n--- Local evaluation (train split) ---")
    data, learner = load_train()
    rng = np.random.default_rng(42)
    train_idx, cal_idx, test_idx = [], [], []
    for lid in range(12):
        mask = np.where(learner == lid)[0]
        perm = rng.permutation(mask)
        n = len(perm); nt = int(n * 0.15)
        test_idx.extend(perm[:nt])
        cal_idx.extend(perm[nt:2 * nt])
        train_idx.extend(perm[2 * nt:])
    cal_idx, test_idx = np.array(cal_idx), np.array(test_idx)

    def evaluate_split(curve_indices, split_name):
        """Evaluate on a split, returning per-curve PMFs and targets for CNN, LCPFN, and ensemble."""
        cnn_pmfs_list, lcpfn_pmfs_list, targets_list = [], [], []
        n_skip = 0

        for ci in curve_indices:
            curve = data[ci]
            obs_idx, obs_vals = get_observed(curve)
            if len(obs_idx) < 17:
                continue
            # Simulate eval task: hide last 16 observed, predict 16 ahead
            kept_idx = obs_idx[:-16]
            kept_vals = obs_vals[:-16]
            target_anchor = kept_idx[-1] + 16
            if target_anchor >= 137 or np.isnan(curve[target_anchor]):
                continue
            target_val = curve[target_anchor]
            lid = int(learner[ci])

            # Prepare CNN input
            vals = kept_vals.astype(np.float32)
            n = len(vals)
            raw = (vals[-SEQ_LEN:] if n >= SEQ_LEN
                   else np.concatenate([np.full(SEQ_LEN - n, vals[0], np.float32), vals]))

            seq = torch.from_numpy(raw).unsqueeze(0).to(DEVICE)
            meta = torch.tensor(
                [[lid, min(n, 50) / 50.0, float(ANCHORS_f[kept_idx[-1]]) / 10000.0]],
                device=DEVICE
            )
            lid_t = torch.tensor([lid], dtype=torch.long, device=DEVICE)
            lv = torch.tensor([float(raw[-1])], device=DEVICE)

            with torch.no_grad():
                delta = torch.stack([m(seq, lid_t, meta) for m in cnn_models]).mean(0)
            cnn_pmf = truncnorm_pmf_batch(lv + delta, torch.full_like(lv, sigma))[0].cpu().numpy()

            # LCPFN native PMF
            lcpfn_pmf = predict_lcpfn_native(
                lcpfn_model, lcpfn_borders, kept_idx, kept_vals, target_anchor
            )

            cnn_pmfs_list.append(cnn_pmf)
            lcpfn_pmfs_list.append(lcpfn_pmf)
            targets_list.append(target_val)

        return (np.array(cnn_pmfs_list), np.array(lcpfn_pmfs_list),
                np.array(targets_list, dtype=np.float32))

    # Evaluate on cal and test
    print("Evaluating on cal split...")
    cal_cnn, cal_lcpfn, cal_targets = evaluate_split(cal_idx, "cal")
    print(f"  Cal samples: {len(cal_targets)}")

    print("Evaluating on test split...")
    te_cnn, te_lcpfn, te_targets = evaluate_split(test_idx, "test")
    print(f"  Test samples: {len(te_targets)}")

    # ── Standalone evaluation ─────────────────────────────────────────────
    print("\n--- Standalone NLL ---")

    def median_nll(pmfs_np, targets_np):
        bin_idx = np.clip((targets_np * N_BINS).astype(int), 0, N_BINS - 1)
        probs = pmfs_np[np.arange(len(targets_np)), bin_idx]
        nlls = -np.log(probs)
        return np.median(nlls), np.mean(nlls)

    cnn_med, cnn_mean = median_nll(te_cnn, te_targets)
    lcpfn_med, lcpfn_mean = median_nll(te_lcpfn, te_targets)
    print(f"  CNN standalone:   median={cnn_med:.4f}  mean={cnn_mean:.4f}")
    print(f"  LCPFN native:     median={lcpfn_med:.4f}  mean={lcpfn_mean:.4f}")

    # Compare with exp020 style (Gaussian approx) for reference
    # (just reuse the existing LCPFN logits but convert to mean→Gaussian)

    # ── Sweep ensemble alpha on cal set ───────────────────────────────────
    print("\n--- Alpha sweep on cal set ---")
    alphas = [0.85, 0.88, 0.90, 0.92, 0.93, 0.95, 0.97, 0.99]
    best_alpha, best_cal_nll = 0.95, 999

    for alpha in alphas:
        log_ens = alpha * np.log(cal_cnn + 1e-30) + (1 - alpha) * np.log(cal_lcpfn + 1e-30)
        ens_pmf = np.exp(log_ens - log_ens.max(axis=1, keepdims=True))
        ens_pmf /= ens_pmf.sum(axis=1, keepdims=True)
        med, mean = median_nll(ens_pmf, cal_targets)
        tag = " <<<" if med < best_cal_nll else ""
        print(f"  α={alpha:.2f}  cal_NLL={med:.4f} (mean={mean:.4f}){tag}")
        if med < best_cal_nll:
            best_cal_nll = med
            best_alpha = alpha

    print(f"\n  Best α={best_alpha:.2f}  cal_NLL={best_cal_nll:.4f}")

    # ── Evaluate best alpha on test set ───────────────────────────────────
    print("\n--- Test evaluation with best alpha ---")
    log_ens = best_alpha * np.log(te_cnn + 1e-30) + (1 - best_alpha) * np.log(te_lcpfn + 1e-30)
    ens_pmf = np.exp(log_ens - log_ens.max(axis=1, keepdims=True))
    ens_pmf /= ens_pmf.sum(axis=1, keepdims=True)
    ens_med, ens_mean = median_nll(ens_pmf, te_targets)
    print(f"  CNN-only:          {cnn_med:.4f}")
    print(f"  LCPFN-only:        {lcpfn_med:.4f}")
    print(f"  Ensemble α={best_alpha:.2f}:  {ens_med:.4f}  (Δ={ens_med - cnn_med:+.4f})")

    # ── Generate submission on eval data ──────────────────────────────────
    print("\n--- Generating submission ---")
    from src.submit import make_submission

    eval_data, eval_learner = load_eval()
    n_eval = len(eval_data)
    pmfs = np.zeros((n_eval, N_BINS), dtype=np.float32)
    n_fallback = 0

    for i in range(n_eval):
        curve = eval_data[i]
        obs_idx, obs_vals = get_observed(curve)
        lid = int(eval_learner[i])

        if len(obs_idx) < 1:
            pmfs[i] = np.ones(N_BINS) / N_BINS
            n_fallback += 1
            continue

        vals = obs_vals.astype(np.float32)
        n = len(vals)
        raw = (vals[-SEQ_LEN:] if n >= SEQ_LEN
               else np.concatenate([np.full(SEQ_LEN - n, vals[0], np.float32), vals]))

        last_obs_idx = obs_idx[-1]
        target_idx = min(last_obs_idx + 16, len(ANCHORS) - 1)

        # CNN prediction
        seq = torch.from_numpy(raw).unsqueeze(0).to(DEVICE)
        meta = torch.tensor(
            [[lid, min(n, 50) / 50.0, float(ANCHORS_f[obs_idx[-1]]) / 10000.0]],
            device=DEVICE
        )
        lid_t = torch.tensor([lid], dtype=torch.long, device=DEVICE)
        lv = torch.tensor([float(raw[-1])], device=DEVICE)
        with torch.no_grad():
            delta = torch.stack([m(seq, lid_t, meta) for m in cnn_models]).mean(0)
        cnn_pmf = truncnorm_pmf_batch(lv + delta, torch.full_like(lv, sigma))[0].cpu().numpy()

        # LCPFN native PMF
        lcpfn_pmf = predict_lcpfn_native(
            lcpfn_model, lcpfn_borders, obs_idx, obs_vals, target_idx
        )

        # Ensemble
        log_ens = best_alpha * np.log(cnn_pmf + 1e-30) + (1 - best_alpha) * np.log(lcpfn_pmf + 1e-30)
        ens = np.exp(log_ens - log_ens.max())
        ens /= ens.sum()
        pmfs[i] = ens

        if i % 100 == 0:
            print(f"  [{i}/{n_eval}]")

    print(f"Done. Fallback: {n_fallback}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / f"exp039_native_a{best_alpha:.2f}.csv"
    make_submission(pmfs, out_path)
    print(f"\nTotal time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
