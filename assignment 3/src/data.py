import h5py
import numpy as np
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent

ANCHORS = np.ceil(16 * 2 ** (np.arange(137) / 8)).astype(int)
N_ANCHORS = 137
N_BINS = 1000
BIN_EDGES = np.linspace(0, 1, N_BINS + 1)


def load_train(path=None):
    """Returns (data[40200, 137], learner[40200])."""
    if path is None:
        path = DATA_DIR / "LCDB11_ER_train.hdf5"
    with h5py.File(path, "r") as f:
        data = f["error rate"][:]
        learner = f["learner"][:].flatten()
    return data, learner


def load_eval(path=None):
    """Returns (data[1000, 137], learner[1000])."""
    if path is None:
        path = DATA_DIR / "LCDB11_ER_eval.hdf5"
    with h5py.File(path, "r") as f:
        data = f["error rate"][:]
        learner = f["learner"][:].flatten()
    return data, learner


def get_observed(curve):
    """Return (indices, values) of non-NaN entries in a curve."""
    valid = np.where(~np.isnan(curve))[0]
    return valid, curve[valid]


def make_val_split(data, learner, seed=42, val_frac=0.15):
    """Stratified train/val split. Returns (train_idx, val_idx)."""
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for lid in range(12):
        mask = np.where(learner == lid)[0]
        perm = rng.permutation(mask)
        n_val = int(len(perm) * val_frac)
        val_idx.extend(perm[:n_val])
        train_idx.extend(perm[n_val:])
    return np.array(train_idx), np.array(val_idx)


def simulate_eval_task(curve):
    """Simulate the eval task on a training curve.

    Hides the last 16 *observed* anchors, predicts the value
    16 anchor indices ahead of the last kept observed anchor.

    Returns (obs_indices, obs_values, target_idx, target_value) or None.
    """
    obs_idx, obs_vals = get_observed(curve)
    if len(obs_idx) < 17:
        return None
    # Keep all but last 16 observed points
    kept = obs_idx[:-16]
    kept_vals = obs_vals[:-16]
    # Target: 16 anchor indices ahead of the last kept anchor
    target_idx = kept[-1] + 16
    if target_idx >= N_ANCHORS or np.isnan(curve[target_idx]):
        return None
    return kept, kept_vals, target_idx, curve[target_idx]
