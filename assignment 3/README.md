# Learning Curve Extrapolation via Neural Ensembles

**Course**: DSAIT4025 — Alternative Learning Strategies, TU Delft
**Author**: Vlad Iftode (Group 3)
**Competition**: Performance Prediction via Learning Curves (Kaggle, TU Delft)
**Best result**: 3.742 median NLL (public leaderboard)

## Problem

Given partial learning curves from the [LCDB-11 dataset](https://arxiv.org/abs/2505.15657), predict the error rate 16 anchor points ahead as a probability mass function (PMF) over 1,000 discrete bins on [0, 1]. The evaluation metric is **median negative log-likelihood (NLL)**.

The training set contains 40,200 curves across 12 learner types and 11 UCI benchmark datasets, each observed at up to 137 anchor points spaced geometrically: `ceil(16 * 2^(n/8))` for n = 0, ..., 136. The evaluation set contains 1,000 held-out curves with the final 16 observed anchors hidden.

## Method

The final model is a **10-seed mu-weighted 1D ResNet CNN ensemble** with post-hoc calibrated truncated Gaussian output.

| Component | Configuration |
|-----------|---------------|
| Architecture | 1D ResNet CNN: 4 residual blocks, 64 channels, kernel size 5 |
| Input | Last 50 observed anchor values (nan-padded), learner ID embedding (16-dim) |
| Prediction target | Delta (target error − last observed value) rather than absolute error rate |
| Loss function | Huber loss (δ = 0.02) with mu-weighting (samples with higher error rates weighted 2–3×) |
| Ensemble | 10 models trained with different random seeds; predictions averaged |
| Output distribution | Truncated Gaussian on [0, 1] with globally calibrated σ = 0.011 |
| Optimizer | AdamW (lr = 1e-3, weight decay = 1e-3) with OneCycleLR scheduler |
| Training | 40 epochs per model, early stopping (patience 8), ~3 min/model on T4 GPU |

### Design rationale

1. **Delta prediction** isolates the extrapolation component from the absolute error level, reducing the dynamic range the network must learn.
2. **Mu-weighting** addresses the observation that high-error-rate learners are disproportionately harder to predict (see [Residual Analysis](#residual-analysis)). Upweighting these samples yielded the largest single-technique improvement (−0.097 NLL per model).
3. **Homogeneous ensembling** with different seeds reduces prediction variance on unseen data. Empirically, 10 identical architectures (3.793 NLL) outperformed a diverse 12-model ensemble of different architectures (3.812 NLL).
4. **Global sigma calibration** at σ = 0.011 was confirmed to be optimal through grid search on the calibration set and independently validated via conformal prediction (the 50th percentile of absolute residuals equals 0.01096).
5. **Huber loss** (δ = 0.02) is robust to the heavy-tailed residual distribution (kurtosis = 21.7), outperforming both MSE and L1 for this metric.

## Experimental workflow

Development followed an AI-assisted iterative process using Claude Code (Anthropic's CLI agent). The human directed strategy and reviewed results; the agent handled code generation, literature search, result analysis, and experiment tracking. This workflow is described in detail in [AI_WORKFLOW.md](AI_WORKFLOW.md).

Over approximately 30 hours across four sessions, 58 named experiments and 50+ sub-variants were conducted on consumer hardware (laptop with 6 GB GPU, Kaggle T4 notebooks). The complete experiment log is in [EXPERIMENTS.md](EXPERIMENTS.md).

## Results

### Score progression

| Experiment | Method | Kaggle NLL | Contribution |
|-----------|--------|-----------|--------------|
| EXP-002 | Power-law fit (a·x^−b + c) | 4.409 | Parametric baseline |
| EXP-004 | Power-law + linear ensemble | 4.206 | Model combination |
| EXP-011 | 1D ResNet CNN, absolute prediction | 3.895 | Learned features outperform parametric fits |
| EXP-016 | CNN with delta prediction, 3-seed ensemble | 3.837 | Delta prediction, global σ calibration |
| EXP-037 | 10-seed CNN ensemble | 3.793 | Variance reduction through ensembling |
| EXP-054 | 10-seed ensemble + mu-weighting | 3.786 | Sample weighting by difficulty |
| **EXP-055** | **10-seed mu-weighted, Huber δ = 0.02** | **3.742** | **Loss function tuning** |

### Negative results

Systematic documentation of failed approaches was maintained to avoid redundant exploration. Key negative results:

| Approach | Experiments | Outcome | Explanation |
|----------|-----------|---------|-------------|
| kNN extrapolation | EXP-003 | 5.138 NLL (Kaggle) | Memorizes training curve patterns; does not generalize |
| Transformer architectures | EXP-022–031 | 4.05–4.50 NLL | Less effective than CNN on short input sequences |
| Per-learner / per-sample sigma | EXP-005, 032, 033 | Degraded | Overfits with only 12 learner categories |
| NLL-optimized training | EXP-013, 043 | Degraded | Model inflates sigma to hedge predictions |
| Heavy-tail distributions (Laplace, Student-t) | EXP-036, 051 | Degraded | Heavier tails worsen median NLL |
| Foundation models (Chronos, LC-PFN) | EXP-039, 040 | Neutral | Pre-trained priors poorly matched to LCDB domain |
| Diverse 12-model ensemble | EXP-042 | 3.812 NLL | Architectural diversity adds noise vs. homogeneous ensemble |
| Mu-weighting + multi-anchor auxiliary loss | EXP-049A | +0.689 NLL | Catastrophic interference between individually beneficial techniques |

### Residual analysis

Analysis of calibration set residuals (n = 6,020) from the best single model:

| Statistic | Value |
|-----------|-------|
| Mean | −0.001 |
| Std | 0.041 |
| Median | 0.000 |
| Kurtosis | 21.7 |
| \|residual\| > 0.02 | 34% |
| \|residual\| > 0.05 | 13% |

The error distribution is approximately symmetric but extremely leptokurtic. The majority of predictions are accurate (median |error| = 0.0055), but 13% of predictions have |error| > 0.05, producing a heavy tail. This analysis motivated mu-weighting: residual variance increases monotonically with predicted error rate (σ = 0.027 for μ < 0.20 vs. σ = 0.072 for μ ∈ [0.60, 0.80)).

### Theoretical bounds

| Quantity | Value |
|----------|-------|
| Achieved NLL | 3.742 |
| Theoretical minimum (zero prediction error, σ = 0.011) | 3.32 |
| Remaining gap | 0.42 NLL |

Reaching NLL 3.5 would require approximately 27% reduction in median prediction error. Reaching 3.0 would require near-perfect point predictions (99.7% error reduction), which appears infeasible with current approaches.

## Key findings

1. **Point prediction quality, not calibration, is the bottleneck.** Five distribution families were evaluated (Gaussian, Laplace, Student-t, KDE, conformal). Global σ = 0.011 is optimal; further improvement requires reducing prediction errors.

2. **Local validation does not predict competition generalization.** EXP-037 exhibited worse local NLL (3.884) but superior Kaggle NLL (3.793) compared to smaller ensembles. Larger ensembles reduce variance on out-of-distribution data.

3. **Mu-weighting provides the largest marginal improvement.** A single-model improvement of −0.097 NLL, orthogonal to ensemble effects, achieved by weighting training samples proportionally to their error rate.

4. **Beneficial techniques can interact destructively.** Mu-weighting (−0.097) and multi-anchor auxiliary loss (−0.077) each improve performance independently, but their combination degrades performance by +0.689 NLL. Technique combinations must be validated empirically.

5. **Homogeneous ensembles outperform diverse ensembles** when the base model is well-tuned. This is consistent with the bias-variance tradeoff: the CNN architecture is already near-optimal for this task, so diversity introduces bias without sufficient variance reduction.

## Repository structure

```
src/                              Core library
  data.py                         Data loading, anchor definitions, stratified splits
  evaluate.py                     NLL evaluation, PMF discretization
  fast_knn.py                     GPU-accelerated kNN and batch PMF generation
  models.py                       Power-law parametric models
  submit.py                       Submission CSV formatting

experiments/                      Experiment scripts (58+)
  exp016_delta_ensemble.py        Delta prediction + 3-seed CNN ensemble
  exp037_big_ensemble.py          10-seed ensemble
  exp047_sample_weight.py         Mu-weighting discovery
  kaggle_exp054_combined.py       Final Kaggle pipeline (CNN + PFN)
  ...

figures/                          Report visualizations
report.tex / report.pdf           LaTeX report
EXPERIMENTS.md                    Complete experiment log
AI_WORKFLOW.md                    AI-assisted workflow description
RESEARCH.md                       Literature review and research notes
docs/                             Session analysis and planning documents
presentation/                     Animated Remotion presentation
```

## Reproduction

### Requirements

Python 3.10+ with: `torch>=2.0`, `numpy>=1.24`, `scipy>=1.10`, `h5py>=3.8`, `pandas>=2.0`, `matplotlib>=3.7`

### Training

```bash
python experiments/kaggle_exp054_combined.py
```

Trains the complete pipeline (custom LC-PFN + 10-seed mu-weighted CNN ensemble + sigma calibration) and generates submission CSVs. Approximately 50 minutes on a T4 GPU.

### Inference with saved weights

```python
import torch
checkpoint = torch.load('experiments/exp055_weights.pt', map_location='cpu', weights_only=False)
# checkpoint contains: cnn_states (10 model state dicts), cnn_sigma, cnn_seeds
# See kaggle_exp054_combined.py for CurveNet architecture and inference procedure
```

## References

1. Adriaensen, S., Rakotoarison, H., Müller, S., & Hutter, F. (2023). Efficient Bayesian Learning Curve Extrapolation using Prior-Fitted Networks. *NeurIPS 2023*. [arXiv:2310.20447](https://arxiv.org/abs/2310.20447)
2. Mohan, A., Rakotoarison, H., Müller, S., & Hutter, F. (2024). From Epoch to Sample Size: Data-driven Priors for LC-PFN. *AutoML 2024 Workshop*. [OpenReview](https://openreview.net/forum?id=neEKHQDTHV)
3. Stirn, A., Joshi, S., & Knowles, D. A. (2023). Faithful Heteroscedastic Regression with Neural Networks. *AISTATS 2023*. [arXiv:2212.09184](https://arxiv.org/abs/2212.09184)
4. Mohr, F., Viering, T. J., & van Rijn, J. N. (2025). LCDB 1.1: An Extended Learning Curve Database. [arXiv:2505.15657](https://arxiv.org/abs/2505.15657)
5. Stoll, D., Franke, J. K., Wagner, D., Stuckenschmidt, H., & Hutter, F. (2024). Scaling Gaussian Processes for Learning Curve Prediction via Latent Kronecker Structure. *NeurIPS 2024*. [arXiv:2410.09239](https://arxiv.org/abs/2410.09239)
6. Ansari, A. F., Stella, L., Turkmen, C., et al. (2024). Chronos: Learning the Language of Time Series. *Amazon Science*. [GitHub](https://github.com/amazon-science/chronos-forecasting)
