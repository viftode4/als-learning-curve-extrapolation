import numpy as np
from scipy.optimize import curve_fit

from .data import ANCHORS


def pow2_func(x, a, b, c):
    """Power law: a * x^(-b) + c"""
    return a * x ** (-b) + c


MODELS = {
    "pow2": {
        "func": pow2_func,
        "p0": [1.0, 0.5, 0.1],
        "bounds": ([0, 0, -0.1], [100, 5, 1.1]),
    },
}


def fit_and_predict(model_name, obs_indices, obs_values, target_idx):
    """Fit parametric model and predict at target anchor index.

    Args:
        model_name: key in MODELS
        obs_indices: array of observed anchor indices
        obs_values: corresponding error rates
        target_idx: anchor index to predict

    Returns:
        (prediction, fit_rmse, params) or None on failure.
    """
    spec = MODELS[model_name]
    func = spec["func"]
    lo, hi = spec["bounds"]
    p0 = list(spec["p0"])
    # Adapt initial asymptote guess
    p0[-1] = np.clip(obs_values[-1], lo[-1] + 0.01, hi[-1] - 0.01)

    x_obs = ANCHORS[obs_indices].astype(float)
    x_pred = float(ANCHORS[target_idx])

    try:
        popt, _ = curve_fit(func, x_obs, obs_values, p0=p0,
                            bounds=(lo, hi), maxfev=5000)
        y_pred = np.clip(func(x_pred, *popt), 0.0, 1.0)
        residuals = obs_values - func(x_obs, *popt)
        fit_rmse = np.sqrt(np.mean(residuals ** 2))
        return y_pred, fit_rmse, popt
    except (RuntimeError, ValueError):
        return None
