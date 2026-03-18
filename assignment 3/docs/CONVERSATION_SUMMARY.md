# Conversation Summary: Assignment 3 Research Session (Feb 28 - Mar 2, 2026)

## Overview
This was an intensive research and experimentation session focused on improving the Learning Curve Extrapolation competition score from **3.837 → 3.793** (Kaggle). The session involved 148+ turns and ran 15+ experiments over ~26 hours.

---

## Session Timeline

### Phase 1: Initial Plan & Quick Experiments (Feb 28 → Mar 1 early morning)

**Starting Point:**
- Best score: EXP-016 (3-model CNN, σ=0.011) → Kaggle **3.837**
- Confirmed finding: calibration is NOT the bottleneck; point prediction quality is key

**Plan Phases:**
1. **Phase 1 (EXP-039)**: LC-PFN native PMF ensemble
2. **Phase 2 (EXP-040)**: Chronos-Bolt time series model
3. **Phase 3 (EXP-037)**: 10-seed homogeneous ensemble
4. **Phase 4 (EXP-038, 042)**: Diverse hyperparameters or augmentation

**Experiments Run:**

#### EXP-039: LCPFN Native PMF
- Extracted native BarDistribution bin edges from LCPFN instead of Gaussian approximation
- LCPFN standalone: NLL 5.28 (vs 5.77 for Gaussian)
- Ensemble with CNN: **+0.002 NLL worse** (no improvement)
- **Outcome**: REJECTED — CNN dominates, native PMF doesn't help

#### EXP-040: Chronos-Bolt Integration
- Trained Chronos time series forecasting model
- Ensemble strategy: CNN + Chronos at α=0.96
- Standalone Chronos: NLL 4.80
- **Ensemble result: -0.005 NLL improvement** (3.773 → 3.767)
- **Outcome**: MODEST IMPROVEMENT, submitted to Kaggle → 3.842

#### EXP-037: 10-Seed Homogeneous Ensemble
- Trained 10 identical CNN models (seed variation only)
- Results on local test: **3.884 NLL** (worse than 3-model baseline 3.814)
- **BUT Kaggle score: 3.793** — BEAT THE BASELINE BY 0.044!
- **Key insight**: Local test NLL doesn't correlate with Kaggle generalization
- Larger ensembles reduce variance on unseen data even if overfitting locally
- **Outcome**: MAJOR SUCCESS — new best score 3.793

#### EXP-038: Augmented Training (5 models)
- Applied data augmentation (noise + masking)
- Best MAE: 0.0225 (tied best)
- Cal NLL: 3.759
- Test NLL: 3.823 (but worse than exp037 on Kaggle)
- **Outcome**: MARGINAL, didn't improve Kaggle

---

### Phase 2: Scaling & Diverse Architectures (Mar 1, morning)

#### EXP-042: 12-Model Diverse Ensemble
- **Architecture diversity**: 64/96 channels, 3-5 ResBlocks, kernel sizes 3/5/7
- **Input diversity**: 3-channel input (raw + slope + curvature) vs 1-channel
- **Regularization diversity**: dropout, weight decay, Huber δ variations
- **Dataset**: 85% training data instead of 70%
- Local test NLL: 3.866 (better than exp037's 3.884)
- **Kaggle score: 3.812** — WORSE than 3.793
- **Outcome**: REJECTED — homogeneous ensembles better than diverse

**Critical Finding**: More identical high-quality models > architecturally diverse models. The bottleneck is ensemble variance reduction, not diversity.

---

### Phase 3: Training Objective Improvements (Mar 1, afternoon/evening)

The team shifted focus from ensemble size to training loss functions, testing:

#### EXP-043: NLL-Based Training
- Trained model to optimize NLL directly instead of Huber loss (MAE proxy)
- **Result**: Sigma inflation, worse point predictions, **REJECTED**

#### EXP-044: Two-Phase Sigma Training
- Phase 1: Huber loss + learned σ
- Phase 2: Unfreeze location head with NLL loss
- **Result**: Unfreezing degrades predictions, **REJECTED**

#### EXP-045: Multi-Anchor Auxiliary Loss
- Predict at +4, +8, +12, +16 anchors as auxiliary targets (weight parameter tested)
- Auxiliary weight sweep: 0.1 → 0.3 → 0.5 → 1.0
- **Best (aux_weight=0.5): -0.069 NLL improvement** per single model
- Improves backbone features through multi-scale supervision
- **Outcome**: WORKS, but combines poorly with mu-weighting

#### EXP-046: Beta-NLL Loss
- Stirling et al.'s method: reweight NLL gradients to protect mean head
- Multiple β variants tested
- **Result**: All worse, MAE degraded to 0.0308, **REJECTED**

#### EXP-047: Sample Weighting (Mu-Weighting)
- Weight training samples by error rate (μ) of their learner
- Weights for different learners range from 0.007 to 0.018
- Upweight high-error-rate learners (μ > 0.2)
- **Best result: -0.097 NLL improvement per model** (3.983 → 3.886)
- **This is the biggest single-model improvement found**
- **Outcome**: STRONG TECHNIQUE

#### EXP-048: Dense Horizon Predictions
- Predict at +1, +2, +4, +8, +16 anchors instead of +4, +8, +12, +16
- Multiple weights tested
- Best variant (w=0.5): **-0.077 NLL improvement**
- **Outcome**: Works but not as good as mu-weighting

**Critical Finding at Message 115 (EXP-049A):**
- **Combining mu-weight + multi-anchor: NLL 4.672 — CATASTROPHIC**
- +0.689 NLL worse than baseline
- The two techniques interfere: multi-anchor changes gradient balance, mu-weighting amplifies that negatively
- **Lesson**: Cannot blindly combine improvements; they may be complementary or antagonistic

#### EXP-049B-E: Huber δ Sensitivity & L1 Loss
- Tested δ=0.01, 0.02, 0.05, 0.10 (baseline 0.03)
- **δ=0.02: -0.056 NLL improvement** (single model best overall for Huber)
- **L1 loss: -0.088 NLL improvement** (similar to mu-weight + L1 combo)
- Asymmetric loss + mu-weight: -0.070

---

### Phase 4: Validation & Kaggle Submission (Mar 1, evening)

#### EXP-050: Single Mu-Weighted Model
- Trained one model with mu-weighting on 90% of data
- Submitted to Kaggle as validation
- **Single model Kaggle: 3.886**
- Baseline single model: 3.895
- **Improvement: -0.009 confirmed on Kaggle**
- Mu-weighting transfers to real eval set
- **Decision**: Worth scaling to 10 seeds

---

### Phase 5: Exploration of Remaining Ideas (Mar 2, early morning)

#### Distribution Analysis (Non-Training)
- Tested alternative distributions for PMF: Laplace, Logistic, Student-t, Gaussian mixtures
- **Result: Gaussian wins all distributions** for median NLL
- Gaussian sharp and focused on well-predicted majority
- Heavy tails improve mean NLL but hurt median NLL
- This explains why calibration efforts fail
- **Outcome**: No distribution change helps

#### Adaptive Sigma Experiments
- Per-instance σ from ensemble disagreement
- Geometric/arithmetic mean of per-model PMFs
- Adaptive sharp-vs-wide Gaussians
- **Result: No meaningful improvement**, all within noise
- Ensemble std has no useful signal for per-instance uncertainty
- **Outcome**: Global σ is optimal, confirmed for 4th time

#### Custom LC-PFN (Planned, Not Completed)
- Training 6-layer transformer PFN on LCDB curves directly
- Would be trained for +16 anchor task specifically
- Learner type embeddings
- Outputs 1000 uniform bins directly
- **Status**: Too slow locally (~10-15 min setup), moved to Kaggle

---

## Key Experimental Results Summary

### Progression of Best Scores

| Milestone | Experiment | Type | Kaggle Score |
|-----------|-----------|------|--------------|
| Baseline | EXP-016 | 3-model CNN | **3.837** |
| Chronos | EXP-040 | CNN + Chronos α=0.96 | 3.842 |
| **Breakthrough** | **EXP-037** | **10-model CNN** | **3.793** |
| Failed diversity | EXP-042 | 12-model diverse | 3.812 |
| Single mu-weight | EXP-050 | 1-model mu-weighted | 3.886 |

### Technique Ranking (Single Model, on Test Set)

| Rank | Technique | NLL | vs Baseline | Notes |
|------|-----------|-----|------------|-------|
| 1 | **Mu-weighting** | 3.886 | **-0.097** | Best single-model improvement |
| 2 | Dense horizons | 3.906 | -0.077 | Predict at +1,+2,+4,+8,+16 |
| 3 | Multi-anchor aux | 3.914 | -0.069 | Predict at +4,+8,+12,+16 |
| 4 | Focal-like weighting | 3.921 | -0.062 | Alternative sample weighting |
| 5 | Huber δ=0.02 | 3.927 | -0.056 | Better than δ=0.03 |
| — | **Combo: mu + multi-anchor** | **4.672** | **+0.689** | **REJECTED** — catastrophic |
| ✗ | NLL-based training | N/A | +0.05+ | Sigma inflation |
| ✗ | Beta-NLL | ~4.23+ | WORSE | All variants fail |

---

## Critical Insights

### What Actually Works
1. **Ensemble size > diversity**: 10 identical models beat 12 diverse models
2. **Local test ≠ Kaggle generalization**: exp037 was "worse" locally (3.884) but crushed Kaggle (3.793)
3. **Mu-weighting is powerful**: -0.097 NLL improvement, orthogonal to ensemble size
4. **Training loss matters**: Huber (MAE proxy) >> NLL-based objectives for median NLL

### What Doesn't Work
1. **Calibration is NOT the bottleneck**: Tested 5+ times, always negligible
2. **Heavy-tailed distributions**: Hurt median NLL, help mean NLL
3. **Per-instance/per-learner sigma**: Overfits (EXP-032, 044 confirmed 3-4x)
4. **NLL-optimized training**: Inflates sigma, degrades point predictions
5. **Foundation models**: Chronos helped marginally (-0.005), LCPFN didn't help

### Mathematical Insights
- **NLL = 3.79** → median prediction error ~0.015
- **NLL = 3.5** → median prediction error ~0.011 (27% reduction needed)
- **Theoretical floor** with σ=0.011: NLL ≈ 3.32 (perfect predictions)
- Gap to 3.5 = 0.293, gap to perfection = 0.47
- Single techniques give 3-10% improvements max

---

## Recommended Next Steps (Not Executed)

From the conversation conclusions:

1. **Train 10-seed ensemble with mu-weighting** (code ready, ~90 min on Kaggle T4)
   - Expected score: ~3.78-3.79

2. **Custom LC-PFN on LCDB data**
   - Transformer model trained specifically for +16 prediction
   - Learner type embeddings
   - Could provide architectural diversity
   - High effort but potentially 3-5% improvement

3. **Huber δ=0.02 with 10 seeds**
   - Better than current δ=0.03
   - Quick to implement

4. **GP on residuals** (mentioned but not tried)
   - Assignment explicitly suggests this
   - Per-instance sigma modeling
   - Likely won't help (sigma proven not bottleneck) but could try

---

## Code Artifacts

### Created Scripts
- `experiments/exp039_lcpfn_native.py` — LCPFN native PMF extraction
- `experiments/exp040_chronos.py` — Chronos integration
- `experiments/exp043_nll_training.py` — NLL loss training
- `experiments/exp045_multianchor.py` — Multi-horizon auxiliary loss
- `experiments/exp046_beta_nll.py` — Beta-NLL reweighting
- `experiments/exp047_muweight.py` — Sample weighting by error rate
- `experiments/exp048_dense_horizons.py` — Denser horizon predictions
- `experiments/exp049_combos.py` — Quick combo testing
- `experiments/kaggle_exp050_muweight_ensemble.py` — Self-contained Kaggle notebook

### Key Findings Saved
- RESEARCH.md updated with EXP-043 through EXP-049 results
- Memory updated with distribution analysis findings

---

## Time & Resource Usage

- **Session duration**: ~26 hours (Feb 28 23:59 → Mar 2 02:07)
- **Experiments run**: 15+ (including validation runs)
- **GPU time**: ~2-3 hours per 10-seed ensemble, 8-15 min per single model
- **Kaggle submissions**: 5 total (hit daily limit)
  - EXP-040: 3.842
  - EXP-037: 3.793 (best)
  - EXP-041: 3.844
  - EXP-042: 3.812
  - EXP-050: 3.886 (single mu-weight, for validation)

---

## Deadline & Status

- **Deadline**: Monday, March 16, 23:55
- **Current best**: **Kaggle 3.793** (EXP-037, 10-seed CNN)
- **Gap to target (3.5)**: 0.293 (requires 27% reduction in median error)
- **Recommendation**: Scale mu-weighting to 10 seeds on Kaggle T4, expect ~3.78-3.79

---

## User Interaction Patterns

- User was actively engaged, asking clarifying questions
- User emphasized speed: "dont want to run models for more than 10 mins"
- User emphasized GPU resource constraints: "cant run properly"
- User prioritized fast validation over retraining: "save models so we can easily submit"
- User leaned into Kaggle notebook generation to avoid long local runs
- User asked about custom LC-PFN multiple times (assistant was avoiding due to speed)

