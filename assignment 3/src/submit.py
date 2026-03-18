import numpy as np
import pandas as pd

from .data import N_BINS


def make_submission(pmfs, output_path):
    """Write submission CSV. pmfs: ndarray (1000, 1000)."""
    assert pmfs.shape == (1000, N_BINS)
    df = pd.DataFrame(pmfs, columns=[f"bin_{i}" for i in range(N_BINS)])
    df.insert(0, "id", np.arange(1000))
    df.to_csv(output_path, index=False)
    print(f"Saved {output_path} — shape {df.shape}, row sums [{pmfs.sum(1).min():.4f}, {pmfs.sum(1).max():.4f}]")
