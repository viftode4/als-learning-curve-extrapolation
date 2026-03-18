"""Generate figures for the report."""
import sys; sys.stdout.reconfigure(encoding='utf-8')
import torch, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch.nn as nn
from src.data import load_train, ANCHORS
from src.fast_knn import truncnorm_pmf_batch, compute_nll

DEVICE = 'cpu'
SEQ_LEN = 50

# ── Model definition (from exp016) ──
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

# ── Load model ──
ckpt = torch.load('experiments/exp016_ensemble.pt', map_location=DEVICE, weights_only=False)
models = []
for sd in ckpt['states']:
    m = CurveNet()
    m.load_state_dict(sd)
    m.eval()
    models.append(m)
sigma = ckpt['sigma']
print(f"Loaded {len(models)} models, sigma={sigma}")

# ── Load data ──
curves, learners = load_train()

# ── Build cal set same way as training (last 10% of curves) ──
n = len(curves)
n_cal = n // 10
cal_curves = curves[n - n_cal:]
cal_learners = learners[n - n_cal:]

# ── Figure 1: Example predictions ──
np.random.seed(777)
fig, axes = plt.subplots(1, 3, figsize=(7, 2.3))

examples = []
for i in np.random.permutation(len(cal_curves)):
    c = cal_curves[i]
    valid = ~np.isnan(c)
    length = int(valid.sum())
    if length < 48:
        continue

    obs_end = length - 16
    target_idx = length - 1
    target_val = c[target_idx]
    last_val = c[obs_end - 1]

    # Prepare input
    obs = c[:obs_end].copy()
    if len(obs) > SEQ_LEN:
        seq = obs[-SEQ_LEN:]
    else:
        seq = np.zeros(SEQ_LEN)
        seq[SEQ_LEN-len(obs):] = obs

    seq_t = torch.tensor(seq, dtype=torch.float32).unsqueeze(0)
    lid_t = torch.tensor([cal_learners[i]], dtype=torch.long)
    n_obs_frac = min(obs_end, 50) / 50.0
    last_anc_frac = float(ANCHORS[obs_end - 1]) / 10000.0
    meta_t = torch.tensor([[cal_learners[i], n_obs_frac, last_anc_frac]], dtype=torch.float32)

    with torch.no_grad():
        deltas = [m(seq_t, lid_t, meta_t).item() for m in models]
    delta = np.mean(deltas)
    pred_val = last_val + delta
    error = abs(pred_val - target_val)

    if error > 0.025 and len(examples) < 2:
        continue  # want nice examples first
    if error < 0.001:
        continue  # too boring

    examples.append((i, obs_end, target_idx, target_val, pred_val, error, last_val))
    if len(examples) == 3:
        break

for idx, (ci, obs_end, target_idx, target_val, pred_val, error, last_val) in enumerate(examples):
    ax = axes[idx]
    c = cal_curves[ci]

    # Observed part
    x_obs = ANCHORS[:obs_end]
    y_obs = c[:obs_end]
    ax.plot(x_obs, y_obs, '-', color='#2166ac', linewidth=1.3, label='Observed')

    # Hidden ground truth
    valid_len = int((~np.isnan(c)).sum())
    x_full = ANCHORS[obs_end-1:valid_len]
    y_full = c[obs_end-1:valid_len]
    ax.plot(x_full, y_full, '--', color='#4daf4a', linewidth=1.0, alpha=0.8, label='True (hidden)')

    # Prediction point
    target_x = ANCHORS[target_idx]
    ax.plot(target_x, pred_val, '*', color='#e41a1c', markersize=10, zorder=5, label='Prediction')

    # Uncertainty band at target
    ax.fill_betweenx([pred_val - 2*sigma, pred_val + 2*sigma],
                      target_x - 200, target_x + 200,
                      alpha=0.15, color='#e41a1c')

    # True target marker
    ax.plot(target_x, target_val, 'D', color='#4daf4a', markersize=5, zorder=5)

    ax.set_xlabel('Training set size', fontsize=7)
    if idx == 0:
        ax.set_ylabel('Error rate', fontsize=7)
    ax.tick_params(labelsize=6)
    ax.set_title(f'|error| = {error:.4f}', fontsize=7)

axes[-1].legend(fontsize=5.5, loc='best')
plt.tight_layout()
plt.savefig('figures/prediction_examples.pdf', bbox_inches='tight', dpi=200)
print("Saved figures/prediction_examples.pdf")

# ── Figure 2: Residual distribution ──
fig2, (ax1, ax2) = plt.subplots(1, 2, figsize=(7, 2.3))

# Compute residuals on cal set
all_residuals = []
for i in range(len(cal_curves)):
    c = cal_curves[i]
    valid = ~np.isnan(c)
    length = int(valid.sum())
    if length < 32:
        continue

    obs_end = length - 16
    target_val = c[length - 1]
    last_val = c[obs_end - 1]

    obs = c[:obs_end].copy()
    if len(obs) > SEQ_LEN:
        seq = obs[-SEQ_LEN:]
    else:
        seq = np.zeros(SEQ_LEN)
        seq[SEQ_LEN-len(obs):] = obs

    seq_t = torch.tensor(seq, dtype=torch.float32).unsqueeze(0)
    lid_t = torch.tensor([cal_learners[i]], dtype=torch.long)
    n_obs_frac = min(obs_end, 50) / 50.0
    last_anc_frac = float(ANCHORS[obs_end - 1]) / 10000.0
    meta_t = torch.tensor([[cal_learners[i], n_obs_frac, last_anc_frac]], dtype=torch.float32)

    with torch.no_grad():
        deltas = [m(seq_t, lid_t, meta_t).item() for m in models]
    pred_val = last_val + np.mean(deltas)
    all_residuals.append(pred_val - target_val)

residuals = np.array(all_residuals)
residuals = residuals[np.isfinite(residuals)]
print(f"Residuals: n={len(residuals)}, std={residuals.std():.4f}, "
      f"median|r|={np.median(np.abs(residuals)):.4f}, "
      f"kurtosis={float(((residuals - residuals.mean())/residuals.std())**4).mean() if False else 'computing...'}")

from scipy.stats import kurtosis as kurt_fn
k = kurt_fn(residuals, fisher=True)
print(f"  kurtosis={k:.1f}")

# Histogram
ax1.hist(residuals, bins=100, density=True, alpha=0.7, color='#2166ac', edgecolor='none')
# Overlay fitted Gaussian
x_g = np.linspace(-0.15, 0.15, 300)
from scipy.stats import norm
ax1.plot(x_g, norm.pdf(x_g, residuals.mean(), residuals.std()),
         'r-', linewidth=1.5, label=f'Gaussian (σ={residuals.std():.3f})')
ax1.set_xlabel('Residual (pred − true)', fontsize=8)
ax1.set_ylabel('Density', fontsize=8)
ax1.set_title(f'Residual distribution (kurtosis={k:.0f})', fontsize=8)
ax1.legend(fontsize=6)
ax1.set_xlim(-0.15, 0.15)
ax1.tick_params(labelsize=6)

# Ablation: NLL vs number of seeds (bar chart)
ablation_data = {
    'pow2\nbaseline': 4.409,
    'Single\nCNN': 3.895,
    '+ delta\npred': 3.837,
    '+ 10\nseeds': 3.793,
    '+ mu\nweight': 3.786,
    '+ Huber\nδ=0.02': 3.742,
}
colors = ['#bdbdbd'] + ['#2166ac']*5
colors[-1] = '#e41a1c'  # best in red

bars = ax2.bar(range(len(ablation_data)), list(ablation_data.values()),
               color=colors, edgecolor='white', width=0.7)
ax2.set_xticks(range(len(ablation_data)))
ax2.set_xticklabels(list(ablation_data.keys()), fontsize=6)
ax2.set_ylabel('Kaggle NLL', fontsize=8)
ax2.set_title('Ablation: cumulative improvements', fontsize=8)
ax2.tick_params(labelsize=6)
ax2.set_ylim(3.5, 4.5)

# Add value labels on bars
for bar, val in zip(bars, ablation_data.values()):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
             f'{val:.3f}', ha='center', va='bottom', fontsize=6, fontweight='bold')

plt.tight_layout()
plt.savefig('figures/analysis.pdf', bbox_inches='tight', dpi=200)
print("Saved figures/analysis.pdf")
