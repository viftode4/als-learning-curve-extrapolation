import numpy as np
from scipy import stats

from .data import N_BINS, BIN_EDGES


def discretize_truncnorm(loc, scale):
    """Truncated Gaussian on [0,1] → 1000-bin PMF."""
    a = (0.0 - loc) / scale
    b = (1.0 - loc) / scale
    cdf_vals = stats.truncnorm.cdf(BIN_EDGES, a, b, loc=loc, scale=scale)
    pmf = np.diff(cdf_vals)
    pmf = np.maximum(pmf, 1e-10)
    pmf /= pmf.sum()
    return pmf


def nll_single(pmf, y_true):
    """NLL for one prediction."""
    bin_idx = min(int(y_true * N_BINS), N_BINS - 1)
    return -np.log(pmf[bin_idx])


def evaluate_predictions(pmfs, targets):
    """Returns (median_nll, mean_nll, all_nlls)."""
    nlls = np.array([nll_single(p, y) for p, y in zip(pmfs, targets)])
    return np.median(nlls), np.mean(nlls), nlls
