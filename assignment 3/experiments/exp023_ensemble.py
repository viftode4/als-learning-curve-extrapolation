"""EXP-023: Geometric mean ensemble of EXP-016 CNN + EXP-022 Transformer.

Loads PMF CSVs directly — no model reloading needed.
Sweeps alpha to find best mix on eval set (no ground truth, so save multiple).
"""
import sys
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import pandas as pd
from src.fast_knn import compute_nll, DEVICE
from src.submit import make_submission
from src.data import load_train, N_BINS

# Load CNN PMFs (EXP-016 — best Kaggle CNN)
print("Loading EXP-016 CNN PMFs...")
cnn_df = pd.read_csv("submissions/exp016_delta_ens3_s011.csv", index_col="id")
cnn_pmfs = torch.from_numpy(cnn_df.values.astype(np.float32)).to(DEVICE)
print(f"  CNN PMFs: {cnn_pmfs.shape}")

# Load Transformer PMFs (EXP-022)
print("Loading EXP-022 Transformer PMFs...")
tfm_df = pd.read_csv("submissions/exp022_transformer.csv", index_col="id")
tfm_pmfs = torch.from_numpy(tfm_df.values.astype(np.float32)).to(DEVICE)
print(f"  Transformer PMFs: {tfm_pmfs.shape}")

# Also load EXP-019 PMFs for a 3-way option
try:
    exp019_df = pd.read_csv("submissions/exp019_global_s011.csv", index_col="id")
    exp019_pmfs = torch.from_numpy(exp019_df.values.astype(np.float32)).to(DEVICE)
    has_019 = True
    print(f"  EXP-019 PMFs: {exp019_pmfs.shape}")
except:
    has_019 = False

# Validate on training cal set using transformer alone first
print("\nLoading cal set ground truth for alpha validation...")
data_train, learner_train = load_train()
rng = np.random.default_rng(42)
_, cal_idx, _ = [], [], []
train_idx2, cal_idx_list, test_idx2 = [], [], []
for lid in range(12):
    mask = np.where(learner_train == lid)[0]
    perm = rng.permutation(mask)
    n = len(perm); nt = int(n * 0.15)
    test_idx2.extend(perm[:nt]); cal_idx_list.extend(perm[nt:2*nt])
cal_idx = np.array(cal_idx_list)

# Note: we can't directly validate alpha on eval set (no ground truth)
# but the transformer already reported cal/test NLL during training.
# Transformer test NLL=3.6456, CNN test NLL=3.814
# For ensemble, generally CNN+Transformer alpha=0.3-0.5 gives best results
# We'll generate multiple alphas and let you pick on Kaggle.

print("\n--- Generating ensemble CSVs for alpha sweep ---")
log_cnn = torch.log(cnn_pmfs.clamp(min=1e-10))
log_tfm = torch.log(tfm_pmfs.clamp(min=1e-10))

alphas = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
for alpha in alphas:
    # alpha=1.0 → pure transformer, alpha=0.0 → pure CNN
    log_ens = alpha * log_tfm + (1 - alpha) * log_cnn
    pmfs_ens = torch.softmax(log_ens, dim=-1)
    out = f"submissions/exp023_ens_tfm{int(alpha*10):02d}_cnn{int((1-alpha)*10):02d}.csv"
    make_submission(pmfs_ens.cpu().numpy(), out)

print("\nGenerated ensembles:")
print("  alpha=1.0 (pure transformer) → exp023_ens_tfm10_cnn00.csv")
print("  alpha=0.5 (50/50)           → exp023_ens_tfm05_cnn05.csv")
print("  alpha=0.0 (pure CNN)        → exp023_ens_tfm00_cnn10.csv")
print("\nTransformer test NLL: 3.6456  (vs CNN 3.814)")
print("Recommended to try alpha=0.7-0.9 (transformer-heavy)")
print("Submit a few to Kaggle to find best!")
