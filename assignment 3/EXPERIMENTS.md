# Experiment Log

**Best score**: EXP-055 — 10-seed mu-weighted CNN (Huber d=0.02), Kaggle **3.742 NLL**

---

## Results Tracker

| Exp | Method | Local NLL | Kaggle NLL | vs Baseline | Status |
|-----|--------|-----------|------------|-------------|--------|
| 001 | Uniform (1/1000 per bin) | 6.908 | — | — | Reference |
| 002 | Power-law fit (a*x^-b+c) | 4.538 | 4.409 | — | Done |
| 003 | kNN extrapolation (GPU) | 3.863 | 5.138 | — | Overfits |
| 004 | Power-law + linear ensemble | 4.318 | 4.206 | — | Done |
| 011 | ResNet CNN, absolute pred, s=0.013 | 4.005 | 3.895 | — | Done |
| **016** | **CNN delta, 3-seed, s=0.011** | **3.814** | **3.837** | **baseline** | Done |
| 019 | 3ch 96ch 6-block, 5-ens | 3.839 | 3.950 | +0.113 | Worse |
| 020 | LC-PFN + CNN blend (a=0.95) | 3.834 | — | -0.003 | Marginal |
| 022 | Large transformer, direct PMF | — | 4.496 | +0.659 | Worse |
| 023 | Transformer ensemble | — | 4.049 | +0.212 | Worse |
| 028 | CNN blend (016+019) | 3.806 | 3.883 | +0.046 | Worse |
| 029 | Transformer MC-Dropout | 3.578 | — | — | Local only |
| 031 | Transformer size sweep (XS-XL) | 4.13-4.22 | — | +0.3-0.4 | Worse |
| 032A | Per-learner sigma | 3.891 | — | +0.077 | Overfits |
| 032B | Mixture epsilon=0.001 | 3.815 | — | +0.001 | Neutral |
| 033 | Frozen sigma head | 4.578 | — | +0.764 | Worse |
| 034 | Power-law + CNN ensemble | 3.822 | — | +0.008 | Worse |
| 035 | Quantile CNN | 4.81 | — | +0.996 | Worse |
| 036A | Residual KDE PMF | 4.146 | — | +0.332 | Worse |
| 036B | Asymmetric Gaussian | 4.185 | — | +0.371 | Worse |
| 036C | Mu-dependent sigma | 3.814 | — | +0.000 | Neutral |
| 036D | Conformal sigma | 3.814 | — | +0.000 | Neutral |
| **037** | **10-seed CNN ensemble, s=0.011** | **3.884** | **3.793** | **-0.044** | Done |
| 038 | 5-model augmented (noise+mask) | — | 3.844 | +0.007 | Neutral |
| 039 | LC-PFN native PMF | 5.28 | — | — | Worse |
| 040 | CNN + Chronos-Bolt blend | — | 3.842 | +0.005 | Neutral |
| 041 | 016+038 8-model blend | — | 3.844 | +0.007 | Neutral |
| 042 | 12-model diverse ensemble | — | 3.812 | -0.025 | Worse than 037 |
| 043 | NLL training (hetero/MDN) | — | — | — | Worse (sigma inflation) |
| 044 | Two-phase sigma calibration | — | — | — | No improvement |
| 045 | Multi-anchor aux loss | 3.906 | — | -0.077 | Done |
| 046 | Beta-NLL loss | — | — | +0.25-0.31 | Worse |
| **047** | **Mu-weighting (sample weight)** | **3.886** | — | **-0.097** | Key technique |
| 048 | Dense horizons (+1/2/4/8/16) | 3.906 | — | -0.077 | Done |
| 049A | Mu-weight + multi-anchor | 4.672 | — | +0.689 | CATASTROPHIC |
| 049B | Mu-weight + Huber d=0.02 | 3.927 | — | -0.056 | Done |
| 049C | Mu-weight + L1 loss | 3.895 | — | -0.088 | Done |
| 049D | First-differences input | 4.094 | — | +0.111 | Worse |
| 049E | Asymmetric loss (under 2x) | 3.913 | — | -0.070 | Done |
| 050 | Single mu-weighted CNN | — | 3.886 | +0.049 | Validation |
| 054 | 10-seed mu-weighted CNN, s=0.012 | 3.871 | 3.786 | -0.051 | Done |
| 054b | CNN+PFN blend a=0.80 | 3.768 | 3.814 | -0.023 | PFN hurts eval |
| **055** | **10-seed mu-weighted Huber d=0.02** | **3.842** | **3.742** | **-0.095** | **BEST** |
| 055b | 11-model mixed (10xd=0.02+1xd=0.03) | 3.840 | 3.751 | -0.086 | Done |

---

## Detailed Notes on Key Experiments

### EXP-002: Power-Law Baseline
- Fit `a*x^(-b)+c` per curve, truncated Gaussian sigma=0.025
- Zero fit failures. Point MAE=0.042.
- Best sigma from grid search [0.01-0.05]

### EXP-003: kNN Extrapolation
- kNN on (anchor_idx, error_val) from training curves. k=15.
- Great local val (3.863) but **overfits on Kaggle** (5.138)
- kNN memorizes training patterns that don't generalize

### EXP-011: First CNN
- 4-ResBlock 1D CNN (335k params), multi-truncation training (830k examples)
- Huber loss, post-hoc sigma calibration (s=0.013)
- CNN learns generalizable curve features. Global sigma beats per-learner.

### EXP-016: Delta Prediction (Baseline for all later work)
- Predict `y_target - last_observed` instead of absolute value
- 3-seed ensemble, sigma=0.011
- Delta prediction reduces error by isolating the extrapolation component

### EXP-037: 10-Seed Ensemble
- Same architecture as 016, just more seeds
- **Worse local NLL (3.884)** but **best Kaggle (3.793)** at the time
- Key insight: larger ensembles reduce variance on truly unseen data

### EXP-047: Mu-Weighting Discovery
- Weight training samples by target error rate: w=2x for mu>0.2, w=3x for mu>0.4
- **-0.097 NLL improvement** — single biggest technique improvement
- High-error learners are harder to predict; upweighting forces the model to pay attention

### EXP-049A: Catastrophic Interference
- Combined mu-weighting (-0.097) with multi-anchor aux loss (-0.077)
- Expected: ~-0.15 improvement. Actual: **+0.689 worse**
- Lesson: always validate technique combinations empirically

### EXP-055: Final Best
- Combines: 10-seed ensemble + mu-weighting + Huber d=0.02 + sigma=0.011
- Each component validated independently before combining
- **3.742 Kaggle NLL** — best submission

---

## Rejected Approaches (Do Not Re-Try)

| Approach | Times Tested | Why It Fails |
|----------|-------------|-------------|
| Per-sample learned sigma | 3x (012, 019, 033) | Always overfits |
| NLL phase-2 fine-tuning | 2x (013, 019) | Degrades point predictions |
| Per-learner sigma | 3x (005, 032A, 032B) | Overfits with only 12 types |
| Transformer for this task | 5x (022-031) | CNN is simply better here |
| Heavy-tail distributions | 3x (036A/B, 051) | Hurts median NLL |
| Quantile regression -> PMF | 1x (035) | Very bad for NLL metric |
| Foundation model blending | 2x (039, 040) | Pre-trained priors don't match |

---

## Residual Analysis

```
Cal set (6,020 samples):
  mean      = -0.001
  std       = 0.041
  median    = 0.000
  kurtosis  = 21.75  (extremely heavy-tailed)
  |r| > 0.02: 34%
  |r| > 0.05: 13%
```

| Mu Range | Count | Std | MAE |
|----------|-------|-----|-----|
| [0.00, 0.20) | 3201 | 0.027 | 0.016 |
| [0.20, 0.40) | 1881 | 0.045 | 0.028 |
| [0.40, 0.60) | 672 | 0.062 | 0.037 |
| [0.60, 0.80) | 198 | 0.072 | 0.039 |
| [0.80, 1.00) | 68 | 0.060 | 0.033 |

Low-error curves (mu < 0.20) are easiest. High-error curves are harder. This motivated mu-weighting.
