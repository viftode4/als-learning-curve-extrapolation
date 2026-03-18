"""EXP-040: Chronos-Bolt foundation model for learning curve prediction.

Completely different model family = maximum ensemble diversity.
Uses chronos-bolt-small (fits 6GB GPU, 250x faster than original).

Strategy:
- Feed observed error rate values as time series
- Get quantile predictions → fit Gaussian → truncated normal PMF
- Clip to [0,1]
- Evaluate standalone, then blend with CNN ensemble
"""
import sys, time, math
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import norm as scipy_norm
from chronos import ChronosBoltPipeline

from src.data import load_train, load_eval, get_observed, ANCHORS, N_BINS
from src.fast_knn import truncnorm_pmf_batch, compute_nll, DEVICE
from src.submit import make_submission

SEQ_LEN = 50
BATCH_SIZE = 64
ANCHORS_f = ANCHORS.astype(np.float32)
OUT_DIR = Path(__file__).resolve().parent.parent / "submissions"

# Chronos-Bolt only supports 9 quantile levels (0.1 to 0.9)
QUANTILE_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
BIN_EDGES = np.linspace(0.0, 1.0, N_BINS + 1)
SQRT2 = math.sqrt(2)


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


def quantiles_to_pmf(quantile_values):
    """Convert 9 quantile predictions to PMF over 1000 uniform [0,1] bins.

    Fit Gaussian from median and inter-quantile range, then build truncated normal PMF.
    """
    qv = np.clip(quantile_values, 0.0, 1.0)

    mu = qv[4]  # median (q=0.5)

    # Estimate sigma from q0.9 - q0.1 range
    range_80 = qv[8] - qv[0]  # q0.9 - q0.1
    z_range = scipy_norm.ppf(0.9) - scipy_norm.ppf(0.1)  # ~2.5631
    sigma_est = max(range_80 / z_range, 0.003)

    # Build truncated normal PMF
    z = (BIN_EDGES - mu) / sigma_est
    cdf = 0.5 * (1 + np.vectorize(math.erf)(z / SQRT2))

    cdf_0, cdf_1 = cdf[0], cdf[-1]
    cdf = (cdf - cdf_0) / (cdf_1 - cdf_0 + 1e-10)

    pmf = np.diff(cdf)
    pmf = np.clip(pmf, 1e-10, None)
    pmf /= pmf.sum()
    return pmf


def main():
    t0 = time.time()
    print("=== EXP-040: Chronos-Bolt Foundation Model ===")
    print(f"Device: {DEVICE}")

    # ── Load Chronos-Bolt ─────────────────────────────────────────────────
    print("Loading Chronos-Bolt-Small...")
    chronos = ChronosBoltPipeline.from_pretrained(
        "amazon/chronos-bolt-small",
        device_map="cuda",
        dtype=torch.float32,
    )
    print("Chronos loaded")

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

    # ── Local evaluation ──────────────────────────────────────────────────
    print("\n--- Local evaluation ---")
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

    def evaluate_split(curve_indices, split_name, max_curves=2000):
        """Evaluate on a split."""
        cnn_pmfs_list, chronos_pmfs_list, targets_list = [], [], []
        n_skip = 0

        if len(curve_indices) > max_curves:
            sub_rng = np.random.default_rng(123)
            curve_indices = sub_rng.choice(curve_indices, max_curves, replace=False)

        batch_contexts = []
        batch_meta = []

        for ci in curve_indices:
            curve = data[ci]
            obs_idx, obs_vals = get_observed(curve)
            if len(obs_idx) < 17:
                n_skip += 1
                continue
            kept_idx = obs_idx[:-16]
            kept_vals = obs_vals[:-16]
            target_anchor = kept_idx[-1] + 16
            if target_anchor >= 137 or np.isnan(curve[target_anchor]):
                n_skip += 1
                continue
            target_val = curve[target_anchor]
            lid = int(learner[ci])
            vals = kept_vals.astype(np.float32)
            n = len(vals)

            raw = (vals[-SEQ_LEN:] if n >= SEQ_LEN
                   else np.concatenate([np.full(SEQ_LEN - n, vals[0], np.float32), vals]))

            # CNN prediction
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

            batch_contexts.append(torch.from_numpy(vals))
            batch_meta.append((cnn_pmf, target_val))

        # Process Chronos in batches
        print(f"  {split_name}: processing {len(batch_contexts)} curves with Chronos...")
        for b_start in range(0, len(batch_contexts), BATCH_SIZE):
            b_end = min(b_start + BATCH_SIZE, len(batch_contexts))
            batch = [batch_contexts[j] for j in range(b_start, b_end)]

            quantiles, mean = chronos.predict_quantiles(
                inputs=batch,
                prediction_length=1,
                quantile_levels=QUANTILE_LEVELS,
            )

            for j in range(len(batch)):
                q_vals = quantiles[j].squeeze().cpu().numpy()
                chronos_pmf = quantiles_to_pmf(q_vals)

                cnn_pmf, target_val = batch_meta[b_start + j]
                cnn_pmfs_list.append(cnn_pmf)
                chronos_pmfs_list.append(chronos_pmf)
                targets_list.append(target_val)

            if b_start % 256 == 0:
                print(f"    [{b_start}/{len(batch_contexts)}]")

        print(f"  {split_name}: {len(targets_list)} samples, {n_skip} skipped")
        return (np.array(cnn_pmfs_list), np.array(chronos_pmfs_list),
                np.array(targets_list, dtype=np.float32))

    cal_cnn, cal_chronos, cal_targets = evaluate_split(cal_idx, "cal", max_curves=2000)
    te_cnn, te_chronos, te_targets = evaluate_split(test_idx, "test", max_curves=2000)

    # ── Standalone evaluation ─────────────────────────────────────────────
    print("\n--- Standalone NLL ---")

    def median_nll(pmfs_np, targets_np):
        bin_idx = np.clip((targets_np * N_BINS).astype(int), 0, N_BINS - 1)
        probs = pmfs_np[np.arange(len(targets_np)), bin_idx]
        nlls = -np.log(probs)
        return np.median(nlls), np.mean(nlls)

    cnn_med, cnn_mean = median_nll(te_cnn, te_targets)
    chr_med, chr_mean = median_nll(te_chronos, te_targets)
    print(f"  CNN standalone:     median={cnn_med:.4f}  mean={cnn_mean:.4f}")
    print(f"  Chronos standalone: median={chr_med:.4f}  mean={chr_mean:.4f}")

    # ── Alpha sweep on cal set ────────────────────────────────────────────
    print("\n--- Alpha sweep on cal set (CNN weight) ---")
    alphas = [0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99]
    best_alpha, best_cal_nll = 0.95, 999

    for alpha in alphas:
        log_ens = alpha * np.log(cal_cnn + 1e-30) + (1 - alpha) * np.log(cal_chronos + 1e-30)
        ens_pmf = np.exp(log_ens - log_ens.max(axis=1, keepdims=True))
        ens_pmf /= ens_pmf.sum(axis=1, keepdims=True)
        med, mean = median_nll(ens_pmf, cal_targets)
        tag = " <<<" if med < best_cal_nll else ""
        print(f"  α={alpha:.2f}  cal_NLL={med:.4f} (mean={mean:.4f}){tag}")
        if med < best_cal_nll:
            best_cal_nll = med
            best_alpha = alpha

    print(f"\n  Best α={best_alpha:.2f}  cal_NLL={best_cal_nll:.4f}")

    # ── Test evaluation ───────────────────────────────────────────────────
    print("\n--- Test evaluation ---")
    log_ens = best_alpha * np.log(te_cnn + 1e-30) + (1 - best_alpha) * np.log(te_chronos + 1e-30)
    ens_pmf = np.exp(log_ens - log_ens.max(axis=1, keepdims=True))
    ens_pmf /= ens_pmf.sum(axis=1, keepdims=True)
    ens_med, ens_mean = median_nll(ens_pmf, te_targets)
    print(f"  CNN-only:          {cnn_med:.4f}")
    print(f"  Chronos-only:      {chr_med:.4f}")
    print(f"  Ensemble α={best_alpha:.2f}:  {ens_med:.4f}  (Δ={ens_med - cnn_med:+.4f})")

    if ens_med < cnn_med - 0.001:
        print("\n--- Generating submission ---")
        eval_data, eval_learner = load_eval()
        n_eval = len(eval_data)
        pmfs = np.zeros((n_eval, N_BINS), dtype=np.float32)

        eval_contexts = []
        eval_meta = []

        for i in range(n_eval):
            curve = eval_data[i]
            obs_idx, obs_vals = get_observed(curve)
            lid = int(eval_learner[i])

            if len(obs_idx) < 1:
                pmfs[i] = np.ones(N_BINS) / N_BINS
                eval_contexts.append(None)
                eval_meta.append(None)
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
                delta = torch.stack([m(seq, lid_t, meta) for m in cnn_models]).mean(0)
            cnn_pmf = truncnorm_pmf_batch(lv + delta, torch.full_like(lv, sigma))[0].cpu().numpy()

            eval_contexts.append(torch.from_numpy(vals))
            eval_meta.append((i, cnn_pmf))

        valid_contexts = [(ctx, meta) for ctx, meta in zip(eval_contexts, eval_meta) if ctx is not None]
        for b_start in range(0, len(valid_contexts), BATCH_SIZE):
            b_end = min(b_start + BATCH_SIZE, len(valid_contexts))
            batch = [valid_contexts[j][0] for j in range(b_start, b_end)]

            quantiles, mean = chronos.predict_quantiles(
                inputs=batch,
                prediction_length=1,
                quantile_levels=QUANTILE_LEVELS,
            )

            for j in range(len(batch)):
                q_vals = quantiles[j].squeeze().cpu().numpy()
                chronos_pmf = quantiles_to_pmf(q_vals)
                idx, cnn_pmf = valid_contexts[b_start + j][1]

                log_ens = best_alpha * np.log(cnn_pmf + 1e-30) + (1 - best_alpha) * np.log(chronos_pmf + 1e-30)
                ens = np.exp(log_ens - log_ens.max())
                ens /= ens.sum()
                pmfs[idx] = ens

            if b_start % 256 == 0:
                print(f"  [{b_start}/{len(valid_contexts)}]")

        OUT_DIR.mkdir(parents=True, exist_ok=True)
        out_path = OUT_DIR / f"exp040_chronos_a{best_alpha:.2f}.csv"
        make_submission(pmfs, out_path)
    else:
        print("\n  Chronos doesn't help — skipping submission.")

    print(f"\nTotal time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
