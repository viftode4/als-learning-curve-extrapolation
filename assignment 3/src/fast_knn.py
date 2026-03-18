"""GPU-accelerated kNN prediction and NLL evaluation."""

import numpy as np
import torch
from .data import ANCHORS, N_BINS, BIN_EDGES, load_train, make_val_split, simulate_eval_task

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BIN_EDGES_T = torch.linspace(0, 1, N_BINS + 1, device=DEVICE)


def build_ratio_db(data, learner, indices=None):
    """Build ratio DB as dict of tensors on GPU. ~0.5s."""
    if indices is None:
        indices = np.arange(len(data))
    ratio_arrays = {}
    for lid in range(12):
        mask = (learner[indices] == lid)
        curves = data[indices[mask]]
        entries_idx, entries_src, entries_tgt = [], [], []
        for anchor in range(121):
            tgt_anchor = anchor + 16
            valid = ~np.isnan(curves[:, anchor]) & ~np.isnan(curves[:, tgt_anchor])
            n = valid.sum()
            if n > 0:
                entries_idx.append(np.full(n, anchor, dtype=np.float32))
                entries_src.append(curves[valid, anchor].astype(np.float32))
                entries_tgt.append(curves[valid, tgt_anchor].astype(np.float32))
        arr = np.column_stack([np.concatenate(entries_idx),
                               np.concatenate(entries_src),
                               np.concatenate(entries_tgt)])
        ratio_arrays[lid] = torch.from_numpy(arr).to(DEVICE)
    return ratio_arrays


def build_val_tasks(data, learner, val_idx):
    """Build val task arrays."""
    last_idx, last_val, lids, targets = [], [], [], []
    for i in val_idx:
        task = simulate_eval_task(data[i])
        if task is not None:
            obs_idx, obs_vals, target_idx, target_val = task
            last_idx.append(obs_idx[-1])
            last_val.append(obs_vals[-1])
            lids.append(learner[i])
            targets.append(target_val)
    return (np.array(last_idx, dtype=np.float32),
            np.array(last_val, dtype=np.float32),
            np.array(lids, dtype=np.int64),
            np.array(targets, dtype=np.float32))


def knn_predict_batch(ratio_arrays, last_idx, last_val, lids, k=15, aw=2.0, vw=2.0):
    """Batch kNN on GPU. Returns (preds, stds, neighbor_vals, neighbor_weights)."""
    N = len(last_idx)
    preds = torch.zeros(N, device=DEVICE)
    stds = torch.zeros(N, device=DEVICE)
    all_nv = torch.zeros(N, k, device=DEVICE)
    all_nw = torch.zeros(N, k, device=DEVICE)

    for lid in range(12):
        mask = torch.from_numpy((lids == lid)).to(DEVICE)
        if mask.sum() == 0:
            continue
        arr = ratio_arrays[lid]  # (M, 3)
        idx = torch.from_numpy(last_idx[lids == lid]).to(DEVICE)  # (n,)
        val = torch.from_numpy(last_val[lids == lid]).to(DEVICE)  # (n,)

        # Distances: (n, M)
        d_a = torch.abs(arr[:, 0].unsqueeze(0) - idx.unsqueeze(1)) / 20.0 * aw
        d_v = torch.abs(arr[:, 1].unsqueeze(0) - val.unsqueeze(1)) / 0.2 * vw
        dists = d_a + d_v

        # Top-K
        _, topk_i = torch.topk(dists, k, dim=1, largest=False)
        topk_d = torch.gather(dists, 1, topk_i)
        topk_tgt = arr[topk_i, 2]  # (n, K)

        w = 1.0 / (topk_d + 1e-6)
        w = w / w.sum(dim=1, keepdim=True)

        p = (w * topk_tgt).sum(dim=1).clamp(0, 1)
        s = torch.sqrt((w * (topk_tgt - p.unsqueeze(1)) ** 2).sum(dim=1))

        preds[mask] = p
        stds[mask] = s
        all_nv[mask] = topk_tgt
        all_nw[mask] = w

    return preds, stds, all_nv, all_nw


def truncnorm_pmf_batch(locs, scales):
    """Batch truncated normal PMF on GPU. (N,) -> (N, 1000)."""
    # CDF via error function: Phi(x) = 0.5 * (1 + erf(x / sqrt(2)))
    edges = BIN_EDGES_T.unsqueeze(0)  # (1, 1001)
    z = (edges - locs.unsqueeze(1)) / scales.unsqueeze(1)  # (N, 1001)
    cdf = 0.5 * (1 + torch.erf(z / 1.4142135623730951))

    # Truncate to [0, 1]: renormalize
    cdf_0 = cdf[:, 0:1]
    cdf_1 = cdf[:, -1:]
    cdf = (cdf - cdf_0) / (cdf_1 - cdf_0 + 1e-10)

    pmf = torch.diff(cdf, dim=1)  # (N, 1000)
    pmf = pmf.clamp(min=1e-10)
    pmf = pmf / pmf.sum(dim=1, keepdim=True)
    return pmf


def kde_pmf_batch(neighbor_vals, neighbor_weights, bandwidth):
    """KDE from weighted neighbors on GPU. (N, K) -> (N, 1000)."""
    N, K = neighbor_vals.shape
    edges = BIN_EDGES_T  # (1001,)

    # For each neighbor, compute CDF at all edges: (N, K, 1001)
    z = (edges.unsqueeze(0).unsqueeze(0) - neighbor_vals.unsqueeze(2)) / bandwidth
    cdf = 0.5 * (1 + torch.erf(z / 1.4142135623730951))

    # Truncate each kernel to [0,1]
    cdf_0 = cdf[:, :, 0:1]
    cdf_1 = cdf[:, :, -1:]
    cdf = (cdf - cdf_0) / (cdf_1 - cdf_0 + 1e-10)

    # PMF per kernel
    pmf_per_kernel = torch.diff(cdf, dim=2)  # (N, K, 1000)

    # Weighted sum
    pmf = (neighbor_weights.unsqueeze(2) * pmf_per_kernel).sum(dim=1)  # (N, 1000)
    pmf = pmf.clamp(min=1e-10)
    pmf = pmf / pmf.sum(dim=1, keepdim=True)
    return pmf


def compute_nll(pmfs, targets):
    """Median NLL on GPU. pmfs: (N, 1000), targets: tensor (N,)."""
    if not isinstance(targets, torch.Tensor):
        targets = torch.from_numpy(targets).to(DEVICE)
    bin_idx = (targets * N_BINS).long().clamp(0, N_BINS - 1)
    probs = pmfs[torch.arange(len(targets), device=DEVICE), bin_idx]
    nlls = -torch.log(probs)
    return nlls.median().item(), nlls.mean().item(), nlls


def run_grid_search(ratio_arrays, last_idx, last_val, lids, targets_np):
    """Run full grid search on GPU. Fast."""
    targets_t = torch.from_numpy(targets_np).to(DEVICE)

    print("=== Fixed sigma (kNN k=15 aw=2 vw=2) ===")
    preds, stds, nv, nw = knn_predict_batch(ratio_arrays, last_idx, last_val, lids)
    errors = torch.abs(preds - targets_t)
    print(f"Point MAE: {errors.mean().item():.4f}, median: {errors.median().item():.4f}")

    for s in [0.010, 0.012, 0.015, 0.018, 0.020, 0.022]:
        pmfs = truncnorm_pmf_batch(preds, torch.full_like(preds, s))
        med, mean, _ = compute_nll(pmfs, targets_t)
        print(f"  sigma={s:.3f}  NLL={med:.3f} (mean={mean:.3f})")

    print("\n=== Adaptive sigma ===")
    best = (999, "")
    for alpha in [0.5, 0.8, 1.0, 1.5, 2.0]:
        for floor in [0.005, 0.008, 0.010, 0.012]:
            sigmas = torch.clamp(alpha * stds, min=floor)
            pmfs = truncnorm_pmf_batch(preds, sigmas)
            med, mean, _ = compute_nll(pmfs, targets_t)
            if med < best[0]:
                best = (med, f"alpha={alpha} floor={floor}")
            if med < 3.92:
                print(f"  alpha={alpha} floor={floor}  NLL={med:.3f}")
    print(f"BEST adaptive: {best[0]:.3f} @ {best[1]}")

    print("\n=== KDE ===")
    best_kde = (999, "")
    for bw in [0.006, 0.008, 0.010, 0.012, 0.015]:
        pmfs = kde_pmf_batch(nv, nw, bw)
        med, mean, _ = compute_nll(pmfs, targets_t)
        if med < best_kde[0]:
            best_kde = (med, f"bw={bw}")
        print(f"  bw={bw}  NLL={med:.3f}")
    print(f"BEST KDE: {best_kde[0]:.3f} @ {best_kde[1]}")

    # Also try different K values
    print("\n=== K sweep (fixed sigma=0.015) ===")
    for k in [5, 10, 15, 20, 30, 50]:
        p, s, _, _ = knn_predict_batch(ratio_arrays, last_idx, last_val, lids, k=k)
        pmfs = truncnorm_pmf_batch(p, torch.full_like(p, 0.015))
        med, _, _ = compute_nll(pmfs, targets_t)
        print(f"  k={k}  NLL={med:.3f}")

    return preds, stds, nv, nw
