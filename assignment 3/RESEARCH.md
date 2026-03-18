# Assignment 3 — Research Notes & Experiment Tracker

**Task**: Learning curve extrapolation — predict value 16 anchors ahead as PMF over 1000 bins
**Metric**: Median NLL
**Current best**: EXP-055 CNN 10-seed mu-weighted Huber δ=0.02 ensemble, Kaggle **3.742**, cal NLL 3.842
**Deadline**: Monday March 16, 23:55
**Competition**: 

---

## Experiment Results Tracker

| Exp | Method | Local NLL | Kaggle NLL | Delta vs 016 | Status |
|-----|--------|-----------|------------|---------------|--------|
| EXP-001 | Uniform baseline | 6.908 | — | +3.094 | Done |
| EXP-002 | Power-law fit | 4.538 | 4.409 | +0.595 | Done |
| EXP-003 | kNN extrapolation | 3.863 | 5.138 | — | Done (overfits) |
| EXP-004 | Power-law + linear ensemble | 4.318 | 4.206 | +0.369 | Done |
| EXP-011 | ResNet CNN, absolute, σ=0.013 | 4.005 | **3.895** | +0.058 | Done |
| **EXP-016** | **CNN delta, 3-ens, σ=0.011** | **3.814** | **3.837** | **baseline** | **BEST** |
| EXP-019 | 3ch 96ch 6-block, 5-ens, σ=0.011 | 3.839 | 3.950 | +0.113 | Done |
| EXP-020 | LCPFN + CNN geo-mean (α=0.95) | 3.834 | — | +0.020 | Done |
| EXP-022 | Large transformer, direct PMF | — | 4.496 | +0.659 | Done |
| EXP-023 | Transformer baseline | — | 4.049 | +0.212 | Done |
| EXP-028 | CNN blend 016+019 | 3.806 | 3.883 | +0.046 | Done |
| EXP-029 | Transformer MC-Dropout | 3.578 | — | — | Done (local only) |
| EXP-031 | Transformer size sweep (XS–XL) | 4.13–4.22 | — | +0.32–0.41 | Done |
| EXP-032A | Per-learner σ | 3.891 | — | +0.077 | WORSE |
| EXP-032B | Mixture ε=0.001 | 3.815 | — | +0.001 | Neutral |
| EXP-033 | Frozen sig_head | 4.578 | — | +0.764 | WORSE |
| EXP-034 | Power-law + CNN ensemble | 3.822 | — | +0.008 | WORSE |
| EXP-035 | Quantile CNN | 4.81 | — | +0.996 | WORSE |
| EXP-036A | Residual KDE PMF | 4.146 | — | +0.332 | WORSE |
| EXP-036B | Asymmetric Gaussian | 4.185 | — | +0.371 | WORSE |
| EXP-036C | Mu-dependent sigma | 3.814 | — | +0.000 | Neutral |
| EXP-036D | Conformal sigma | 3.814 | — | -0.000 | Neutral |
| EXP-036E | KDE + Gaussian blend | 3.830 | — | +0.016 | WORSE |
| EXP-036F | Fine Gaussian + Uniform | 3.814 | — | +0.000 | Neutral |
| **EXP-037** | **10-seed CNN ensemble, σ=0.011** | **3.884** | **3.793** | **-0.044** | **BEST** |
| EXP-038 | 5-model augmented (noise+mask) | — | 3.844 | +0.007 | Done |
| EXP-039 | LCPFN native PMF ensemble | 5.28 | — | — | WORSE |
| EXP-040 | CNN+Chronos-Bolt blend | — | 3.842 | +0.005 | Done |
| EXP-041 | 016+038 8-model blend | — | 3.844 | +0.007 | Done |
| EXP-042 | 12-model diverse ensemble | — | 3.812 | -0.025 | Done |
| EXP-043 | NLL training (hetero/MDN) | — | — | — | WORSE (σ inflation) |
| EXP-044 | Two-phase sigma calibration | — | — | — | No improvement |
| EXP-045 | Multi-anchor aux loss (+1/2/4/8/16) | 3.906* | — | -0.077* | Done |
| EXP-046 | Beta-NLL | — | — | +0.25–0.31 | WORSE |
| EXP-047 | Sample weighting (mu-weight) | 3.886* | — | -0.097* | Done |
| EXP-048 | Dense horizons (+1/2/4/8/16 w=0.5) | 3.906* | — | -0.077* | Done |
| EXP-049A | mu-weight + multi-anchor combo | 4.672 | — | +0.689 | WORSE |
| EXP-049B | mu-weight + Huber δ=0.02 | 3.927 | — | -0.056 | Done |
| EXP-049C | mu-weight + L1 loss | 3.895 | — | -0.088 | Done |
| EXP-049D | First-differences input | 4.094 | — | +0.111 | WORSE |
| EXP-049E | Asymmetric loss (under 2x) | 3.913 | — | -0.070 | Done |
| EXP-050 | Single mu-weighted CNN | — | 3.886 | +0.049 | Done |
| EXP-054 | CNN-only 10-seed mu-weighted, σ=0.012 | 3.871 | 3.786 | -0.051 | Done |
| EXP-054 blend | CNN+PFN α=0.80, σ=0.012 | 3.768 | 3.814 | -0.023 | WORSE (PFN hurts eval) |
| **EXP-055** | **10-seed mu-weighted Huber δ=0.02, σ=0.011** | **3.842** | **3.742** | **-0.095** | **BEST** |
| EXP-055 mixed | 11-model (10×δ=0.02 + 1×δ=0.03), σ=0.011 | 3.840 | 3.751 | -0.086 | Done |

---

## Key Findings

### What Works
- **Delta prediction** (predict y_target - last_val): huge improvement over absolute prediction
- **ResNet CNN** with 4 ResBlocks, 64 channels: best architecture so far
- **Multi-truncation data augmentation**: multiple truncation points per curve during training
- **Global sigma calibration** (σ=0.011): consistently beats per-learner and per-sample sigma
- **3-model ensemble**: reduces variance, improves by ~0.1 NLL over single model
- **Huber loss** (δ=0.03): better than MSE for training point predictions

### What Doesn't Work
- **Per-learner sigma**: overfits even with just 12 values (confirmed 3x: EXP-005, EXP-032A, EXP-032B)
- **Learned sigma head**: always learns too-wide sigma (EXP-012, EXP-033)
- **NLL Phase 2 fine-tuning**: always degrades loc_head predictions (EXP-013, EXP-019)
- **Transformer models**: all worse than CNN (EXP-022, 023, 029, 030, 031) — no overfitting, just less effective
- **KDE/empirical residual distribution**: heavy tails (kurtosis=21.7) ruin it (EXP-036A)
- **Quantile regression → PMF**: very bad for NLL metric (EXP-035)
- **Power-law fitting**: too noisy standalone (MAE=0.041), adds no diversity (EXP-034)
- **Mu-dependent sigma**: converges to constant σ=0.011 (EXP-036C)
- **Conformal prediction**: 50th percentile of |residuals| = 0.01096 ≈ our σ=0.011 (EXP-036D)

### Critical Insight
**Calibration is NOT the bottleneck — point prediction quality is.**
- Residual analysis: std=0.041, but median |residual|=0.0055
- Kurtosis=21.7 (extremely heavy-tailed): most predictions are excellent, some are terrible
- Global σ=0.011 is provably optimal (matches conformal 50th percentile exactly)
- Improvement must come from reducing the number/magnitude of bad predictions

---

## Research: Techniques to Explore

### Source 1: Assignment Tips ((assignment spec removed) Appendix A)

The assignment specification explicitly suggests:
1. Parametric models (power-law, MMF4, etc.)
2. Simple models first
3. Timeseries modeling / foundation models
4. Training a transformer on training curve data
5. Developing heuristic models
6. Training a transformer on Bayesian prior (LC-PFN style)
7. **Conformal prediction** for calibration → TESTED, no improvement
8. **GP for residuals** after parametric model fit → NOT YET TRIED
9. Learner identity helps → already using

### Source 2: Lecture Notes

**Week 2 — PFNs**:
- PFN = transformer trained to perform Bayesian inference in one forward pass
- Outputs PMF via BarDistribution (discretized bins)
- **Key insight**: Bucket edges should have **equal probability under the prior**, not equal width
- LC-PFN: pretrained for learning curve extrapolation (NeurIPS 2023)
- Research direction: "learn the prior" (currently hand-tuned for LC-PFN)
- Custom prior: Exercise 10 in PFN notebook shows how to design your own prior

**Week 3 — Learning Curves**:
- ~15% of LCDB curves are ill-behaved (non-monotone, non-convex)
- Learner-dependent: LDA 37.7% ill-behaved, trees 1.5%
- Curve fitting hard: use 1000s of random initializations
- Power law `L ≈ A/N^α + B/D^β + C` for deep learning scaling

### Source 3: Web Research

**Paper: "From Epoch to Sample Size" (AutoML 2024 Workshop)**
- [OpenReview](https://openreview.net/forum?id=neEKHQDTHV)
- Two data-driven priors for LC-PFN:
  1. **Parametric Mixture Model**: Fit MMF4/WBL4 to LCDB, Gaussian mixture over parameters
  2. **Real Data LC-PFN**: Train directly on LCDB curves
- Result: Real Data LC-PFN improves in **78% of experiments** over original prior
- Directly relevant to our competition

**Paper: "Faithful Heteroscedastic Regression" (Stirn et al. 2023)**
- [arXiv](https://arxiv.org/abs/2212.09184)
- Joint mean+variance training via Gaussian NLL degrades mean predictions
- Fix: **beta-NLL loss** reweights gradients to protect mean head
- Confirms our EXP-013/EXP-019/EXP-033 failures
- Alternative: freeze mean head entirely (our approach) but need better sigma init/regularization

**Paper: "Scaling GPs for LC Prediction via Latent Kronecker Structure" (NeurIPS 2024)**
- [arXiv](https://arxiv.org/abs/2410.09239)
- Kronecker GP for learning curves: O(n³+m³) instead of O(n³m³)
- Matches transformer performance
- Could provide per-instance uncertainty from GP posterior variance

**Chronos (Amazon, time series foundation model)**
- [GitHub](https://github.com/amazon-science/chronos-forecasting)
- Tokenizes time series → discrete bins → T5 architecture → cross-entropy over bins
- Outputs PMF directly (compatible with our format)
- Chronos-2 (Oct 2025) improved short-context performance
- Concern: our sequences are very short (5-50 points)

**Temperature/STD Scaling for PMF**
- [GETS: Ensemble Temperature Scaling (ICLR 2025)](https://openreview.net/pdf?id=qgsXsqahMq)
- For truncated Gaussian: temperature scaling ≡ sigma scaling
- Already optimal at σ=0.011 (confirmed by conformal analysis)
- Would only help if we switch to learned PMF output

---

## Promising Approaches (Prioritized)

### Tier A: Most Likely to Help

#### A1. LC-PFN Native PMF Ensemble
- **Effort**: Low (code exists from EXP-020)
- **Idea**: Extract raw `softmax(logits)` from LC-PFN instead of going through mean → Gaussian
- **Why**: LC-PFN's native PMF captures asymmetric uncertainty, heavy tails
- **Current**: EXP-020 used LCPFN mean + Gaussian σ → 5.77 NLL alone, 3.834 blended
- **Expected**: Native PMF might be better for ensemble diversity
- **Risk**: LC-PFN has 18% catastrophic failures; native PMF may be worse for those

#### A2. More CNN Seeds + Data Augmentation
- **Effort**: Medium (training time ~2-3 hours)
- **Idea**: Train 7-10 CNN models (vs current 3), add noise augmentation
- **Why**: More ensemble diversity → reduced prediction variance → fewer large errors
- **Types**: Gaussian noise on y-values, random anchor masking, different seeds
- **Risk**: Low — standard technique, guaranteed to not hurt

#### A3. Train Custom LC-PFN on LCDB Data
- **Effort**: High (need to design prior, train transformer)
- **Idea**: Based on "From Epoch to Sample Size" paper — fit parametric models to LCDB, use as prior
- **Why**: Original LC-PFN prior is for epoch curves, not sample-size curves; data-driven prior improves 78%
- **Approach**:
  1. Fit MMF4/power-law to all 40200 training curves
  2. Build Gaussian mixture over fitted parameters
  3. Sample synthetic curves from this mixture
  4. Train PFN transformer on these
- **Risk**: High effort, but paper shows clear improvement

### Tier B: Worth Exploring

#### B1. GP on Residuals (Per-Learner)
- **Effort**: Medium
- **Idea**: Fit sparse GP per learner type on CNN residuals → per-instance sigma from GP variance
- **Why**: Assignment explicitly suggests this; GP gives principled uncertainty
- **Approach**: Features = (curve_length, last_val, cnn_prediction, curve_slope)
- **Risk**: ~3350 curves per learner → feasible for GP; but sigma is already optimal globally

#### B2. Chronos Foundation Model as Ensemble Member
- **Effort**: Medium (install + inference)
- **Idea**: Run Chronos on learning curves, extract PMF, blend with CNN
- **Why**: Completely different model family → maximum diversity
- **Risk**: Short sequences (5-50 points) may be too short for Chronos

#### B3. Multi-Anchor Prediction (Auxiliary Loss)
- **Effort**: Medium (modify training)
- **Idea**: Predict multiple future anchors (+4, +8, +12, +16), use auxiliary loss
- **Why**: Self-supervision signal → more stable predictions at +16
- **Risk**: Changes training pipeline, might not help

### Tier C: Lower Priority

#### C1. Beta-NLL Loss for Sigma Training
- Based on Stirn et al. 2023
- Reweight NLL gradients to protect mean head during sigma learning
- More principled than freeze+train approach of EXP-033

#### C2. Isotonic Regression on PIT Values
- Calibrate predicted CDF using isotonic regression on probability integral transform
- Concern: calibrates marginal coverage, may not help median NLL

#### C3. Curriculum Learning
- Train on easy predictions first (high-anchor, smooth curves)
- Complex to implement, unclear benefit

---

## Rejected Approaches — DO NOT Re-try

| Approach | Experiments | Reason |
|----------|-------------|--------|
| Per-sample learned sigma | EXP-012, EXP-019 | Overfits |
| NLL Phase 2 (unfrozen loc_head) | EXP-013, EXP-019 | Always degrades predictions |
| Per-learner sigma | EXP-005, EXP-032A | Overfits (confirmed 3x) |
| Adaptive sigma from recent noise | EXP-005 | Worse than global |
| Large transformer + direct PMF | EXP-022 | 4.496 Kaggle |
| KDE/empirical residual PMF | EXP-036A | Heavy tails ruin distribution |
| Asymmetric Gaussian | EXP-036B | Worse than symmetric |
| Mu-dependent sigma | EXP-036C | No benefit (converges to constant) |
| Quantile regression → PMF | EXP-035 | Very bad for NLL (4.81) |
| Power-law ensemble | EXP-034 | PL too noisy (MAE=0.041), no diversity |

---

## Residual Analysis (from EXP-036)

```
Cal set (6020 samples):
  mean     = -0.001117
  std      = 0.041005
  median   = 0.000000
  skew     = -0.363
  kurtosis = 21.754 (extremely heavy-tailed!)
  min      = -0.426
  max      = +0.549
  |r| > 0.02: 2075/6020 (34%)
  |r| > 0.05:  789/6020 (13%)
```

By prediction value (mu):
| Mu range | n | std | MAE |
|----------|------|-------|-------|
| [0.00, 0.20) | 3201 | 0.027 | 0.016 |
| [0.20, 0.40) | 1881 | 0.045 | 0.028 |
| [0.40, 0.60) | 672 | 0.062 | 0.037 |
| [0.60, 0.80) | 198 | 0.072 | 0.039 |
| [0.80, 1.00) | 68 | 0.060 | 0.033 |

Low-error curves (mu < 0.20) are easiest to predict. High-error curves are harder and noisier.

---

## Kaggle Submission Log

| Date | Submission | Kaggle NLL | Notes |
|------|-----------|------------|-------|
| 2026-02-27 | exp002_pow2 | 4.409 | First parametric |
| 2026-02-27 | exp003_knn | 5.138 | Overfits |
| 2026-02-27 | exp004_ensemble | 4.206 | Power-law + linear |
| 2026-02-27 | exp011_cnn | **3.895** | First CNN |
| 2026-02-28 | exp016_delta_ens3 | **3.837** | Current best |
| 2026-02-28 | exp019_global | 3.950 | 3ch arch, worse |
| 2026-02-28 | exp028_blend | 3.883 | 016+019 blend |
| 2026-02-28 | exp023_tfm | 4.049 | Transformer |
| 2026-02-28 | exp022_tfm_pmf | 4.496 | TFM direct PMF |
| | *5/day limit hit* | | |

**Pending submissions** (not yet uploaded):
- exp029_tfm_mc_T0.7.csv (local 3.578 — MC-Dropout transformer)
- exp032_mixture.csv (local 3.815 — CNN + mixture)

---

## References

1. [LC-PFN: Efficient Bayesian Learning Curve Extrapolation (NeurIPS 2023)](https://arxiv.org/abs/2310.20447)
2. [From Epoch to Sample Size: Data-driven Priors for LC-PFN (AutoML 2024)](https://openreview.net/forum?id=neEKHQDTHV)
3. [Faithful Heteroscedastic Regression (Stirn et al. 2023)](https://arxiv.org/abs/2212.09184)
4. [LCDB 1.1: Learning Curves Are More Ill-Behaved (2025)](https://arxiv.org/abs/2505.15657)
5. [Scaling GPs for LC Prediction via Latent Kronecker (NeurIPS 2024)](https://arxiv.org/abs/2410.09239)
6. [Chronos: Time Series Foundation Model (Amazon)](https://github.com/amazon-science/chronos-forecasting)
7. [GETS: Ensemble Temperature Scaling (ICLR 2025)](https://openreview.net/pdf?id=qgsXsqahMq)
8. [LC-PFN GitHub](https://github.com/automl/lcpfn)

---

## Key Code Files

| File | Purpose |
|------|---------|
| `src/data.py` | `load_train()`, `load_eval()`, `get_observed()`, `ANCHORS`, `N_BINS`, `simulate_eval_task()` |
| `src/fast_knn.py` | `truncnorm_pmf_batch()`, `compute_nll()`, `kde_pmf_batch()`, `DEVICE` |
| `src/submit.py` | `make_submission()` |
| `experiments/exp016_delta_ensemble.py` | EXP-016 training script (current best) |
| `experiments/exp016_ensemble.pt` | Saved 3-model ensemble + sigma |
| `experiments/exp016_submit.py` | EXP-016 submission generation |
| `experiments/exp020_lcpfn_submit.py` | LCPFN + CNN ensemble submission |
| `experiments/exp032_calibration.py` | Per-learner σ, mixture, combined calibration |
| `experiments/exp033_frozen_sighead.py` | Frozen loc_head + trained sig_head |
| `experiments/exp034_powerlaw_ens.py` | Power-law + CNN ensemble |
| `experiments/exp035_quantile_cnn.py` | Quantile regression CNN |
| `experiments/exp036_conformal_pmf.py` | Conformal/residual/asymmetric PMF experiments |
| `submissions/` | All Kaggle submission CSVs |

## Related Project Files

| File | Purpose |
|------|---------|
| `TODO.md` | Prioritized next steps |
| `RESEARCH.md` | This file — full research + experiment tracker |
| `EXPERIMENTS.md` | Older experiment log (EXP-001 through EXP-021) |
| `(assignment spec removed)` | Assignment specification (tips in Appendix A) |
| `lectures/week02/notes.md` | PFN lecture notes |
| `lectures/week03/notes.md` | Learning curves lecture notes |
| `lectures/week02/PFN_notebook_new2026.ipynb` | PFN lab notebook (BarDistribution, custom prior) |
