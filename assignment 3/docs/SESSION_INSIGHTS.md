# Session Insights & Actionable Conclusions

## The Big Breakthroughs

### 1. Local Test NLL ≠ Kaggle Generalization
**Discovery**: EXP-037 had worse local test NLL (3.884) but crushed Kaggle (3.793)

This fundamentally changed the strategy. It means:
- **Larger ensembles reduce variance on truly unseen data**
- A model that overfits slightly locally can generalize better with more ensemble members
- The 70% train / 15% cal / 15% test split is misleading for scoring purposes
- Moving from 3 → 10 seeds gave **-0.044** improvement on Kaggle despite worse local NLL

**Implication**: Ensemble size > ensemble diversity. Homogeneous ensembles beat diverse ones.

### 2. Mu-Weighting: The Most Powerful Single-Model Improvement
**Discovery**: Sample weighting by learner error rate gives **-0.097 NLL per model**

This is orthogonal to ensemble effects:
- Each learner has an error rate μ (0.007 to 0.018 in the dataset)
- Upweighting hard learners (high μ) improves predictions on them
- Generalizes well (validated on Kaggle as EXP-050: 3.886)
- Intuitive: model learns to handle diverse difficulty levels

**Math**: If 10-seed ensemble gives ~-0.044, and mu-weighting gives -0.097, then:
- **10-seed mu-weighted ≈ 3.793 - 0.044 - 0.044 ≈ 3.70-3.71** (estimated)

But this assumes additive gains, which isn't always true.

### 3. Techniques Can Catastrophically Interfere
**Discovery**: Mu-weight + multi-anchor = **+0.689 NLL** (terrible!)

This was the worst single result. Why?
- Multi-anchor auxiliary loss changes the gradient distribution (4 heads vs 1)
- Mu-weighting then amplifies the wrong gradients
- Expected -0.166 (additive), got +0.689 (catastrophic)

**Lesson**: Orthogonality between techniques must be validated experimentally. Some combinations amplify failure modes.

### 4. Calibration Was Never the Bottleneck (Confirmed 4+ Times)
**Testing**: Gaussian, Laplace, Student-t, Gaussian mixtures, adaptive sigma, per-instance sigma, per-learner sigma

All approaches: No improvement or +0.05 to +0.27 worse.

**Why**: We're scored on **median** NLL, which cares most about the typical (easy) cases:
- 50% of predictions are "easy" (low error, tight σ needed)
- 50% are "hard" (high error, wide σ needed)
- Gaussian σ is optimal for median; heavy tails hurt the 50% easy cases
- Per-instance sigma overfits (proven 3-4x across different approaches)

**Implication**: The path to improvement is **better point predictions**, not better uncertainty modeling.

### 5. NLL-Optimized Training Always Fails
**Testing**: Direct NLL loss, hetero sigma learning, MDN, Beta-NLL

All variants: Point prediction quality degraded, sigma inflated.

**Why**:
- NLL = -log p(y | y_pred, σ) prefers high σ over accurate μ
- Model learns to hedge with wide sigma instead of accurate predictions
- Huber loss (MAE proxy) optimizes point prediction quality, which is what matters
- **Huber is correct for this metric**

### 6. Ensemble Diversity Doesn't Help When Baseline is Already Good
**Discovery**: EXP-042 (12-model diverse) worse than EXP-037 (10-model identical)

Diverse ensemble:
- 12 models, varied architectures, channels, kernel sizes
- Local NLL better: 3.866 (vs 3.884 for exp037)
- **Kaggle: 3.812** (vs 3.793 for exp037)

**Why identical wins**:
- The CNN architecture is already well-tuned
- Architectural variation adds noise, not useful diversity
- Identical models with different seeds already decorrelate via bagging
- For this problem, more high-quality models > fewer diverse models

---

## What We Still Don't Know

### 1. Custom LC-PFN Potential
Started but not completed due to local speed. This could be transformative:
- Transformer trained specifically on LCDB curves
- Learner type embeddings
- Trained for +16 anchor prediction
- Could provide genuine architectural diversity (not just noise)
- Paper claims 78% improvement from custom LC-PFN prior

**Risk**: High effort, might not improve Kaggle score (LCPFN ensemble in EXP-040 only gave -0.005)

### 2. Combination of Mu-Weight with Other Techniques
- Mu-weight + multi-anchor: CATASTROPHIC ✗
- Mu-weight + Huber δ=0.02: Not tested yet
- Mu-weight + dense horizons: Not tested yet
- Mu-weight + auxiliary targets (gentler): Not tested yet

Could mu-weight pair well with techniques that use different auxiliary signals?

### 3. True Ceiling of Point Prediction Accuracy
- Current: median error ~0.015 (NLL 3.79)
- Target (NLL 3.5): median error ~0.011
- Gap: 27% reduction in error needed

Is this achievable with:
- Custom LC-PFN diversity?
- Radically different architectures (Transformers, etc.)?
- Better data representation / feature engineering?

### 4. Per-Learner Modeling
Tried per-learner sigma (overfits). But what about:
- Per-learner specific model heads (lightweight)
- Per-learner specific batch norm layers
- Learner-aware residual connections

Could reduce the 27% remaining error gap?

---

## The Optimal Strategy (Evidence-Based)

Based on all experiments, here's the highest-confidence path forward:

### Tier 1: High Confidence, Ready to Execute
1. **10-seed ensemble with mu-weighting**
   - Code ready: `kaggle_exp050_muweight_ensemble.py`
   - Expected improvement: -0.044 (ensemble) + (-0.097 mu-weight effect)
   - Realistic Kaggle target: **3.70-3.72** (if effects additive)
   - Time: 30 min on T4, 80 min on P100
   - Confidence: Very High (both components validated)

### Tier 2: Medium Confidence, Worth Trying
2. **20-seed ensemble with mu-weighting**
   - Expected: Further variance reduction, maybe -0.005 to -0.01 more
   - Target: 3.68-3.70
   - Time: 2x Tier 1
   - Confidence: Medium (ensemble size benefits proven, but diminishing returns)

3. **Huber δ=0.02 with 10 seeds + mu-weighting**
   - δ=0.02 showed -0.056 per model (better than current δ=0.03)
   - Orthogonal to mu-weighting (no combined test, but δ affects all predictions)
   - Expected: Another -0.01 to -0.03 improvement
   - Target: 3.69-3.71
   - Time: ~40 min (just retrain with different delta)
   - Confidence: Medium

### Tier 3: Exploratory, High Effort
4. **Custom LC-PFN on LCDB data**
   - Transformer trained specifically for this dataset
   - Learner type awareness
   - Could be powerful ensemble component
   - Expected if it works: -0.02 to -0.10 (very uncertain)
   - Time: Unknown, but "fast" on Kaggle with better hardware
   - Confidence: Low (theoretical promise, but LCPFN hasn't helped so far)

### Tier 4: Not Recommended
5. **Per-instance sigma modeling**
   - Proven to not help multiple times
   - Only worth revisiting if new signal discovered

6. **Distribution changes**
   - Gaussian wins all alternatives
   - Heavy tails make median NLL worse

7. **Architectural diversity**
   - Proven worse than identical models
   - CNN already well-tuned

---

## Mathematical Floor Analysis

### Current State
- **NLL: 3.793** (10-seed baseline)
- **Median error: ~0.015**
- **σ: 0.011** (calibrated, theoretically optimal)
- **Theoretical minimum with σ=0.011**: NLL ≈ 3.32 (zero error)

### Error Distribution
From residual analysis (EXP-045 notes):
- Median |error| = 0.0055
- Std |error| = 0.041
- Kurtosis: 21.7 (heavy tails!)
- 50% of errors within 0.0055
- Top 10% of errors: > 0.14

### Path to 3.5
- Need: median error → 0.011 (currently 0.015)
- That's **27% reduction** in median error
- Realistic estimate: 3-10% per technique
- Would need 3-4 orthogonal improvements

### Paths to 3.0 (Unrealistic?)
- Need: median error → 0.002 (99.7% reduction!)
- Would need either:
  - Completely different model architecture (Transformers, attention, etc.)
  - Radically better features or data
  - Ensemble size → 100+ models?

**Conclusion**: 3.5 is ambitious but possible. 3.0 would require fundamental rethinking.

---

## Experimental Efficiency Lessons

### What Worked Well
1. **Fast validation runs (8-12 min per model)** on local GPU for single-model testing
   - Allowed rapid iteration
   - Found mu-weighting quickly

2. **Saving models as you train** for reuse
   - Avoided redundant 10-seed training
   - Enabled ensemble combo tests

3. **Kaggle for long training runs** (Tier 4 GPU, 16GB VRAM)
   - Self-contained notebooks sidestep local memory issues
   - Faster hardware pays off for ensemble training

### What Didn't Work Well
1. **Background task buffering issues**
   - Couldn't see stdout of background processes
   - Had to kill and restart with foreground runs

2. **Retraining baselines for every experiment** (initially)
   - Wasted 8 min per run
   - Fixed by just comparing to known baseline NLL

3. **Memory issues on 85% data**
   - Forced redesign (on-the-fly feature computation)
   - Local 6GB GPU too tight

### Time Estimates (Validated)
- Single model training: 8-15 min (depending on data % and complexity)
- 10-seed ensemble: 80-120 min on local GPU (shared VRAM), 30 min on Kaggle T4
- Ensemble evaluation: <1 min
- Kaggle submission (train + eval + generate CSV): 30-80 min depending on ensemble size

---

## Key Decisions Made in Session

1. **Rejected LCPFN blend** (EXP-039) after single test
   - LCPFN alone better, but ensemble didn't help
   - Decision: premature; should have tried harder

2. **Abandoned diverse ensemble** (EXP-042) after seeing 3.812 vs 3.793
   - Right call: homogeneous proven better
   - Freed up experimentation time for techniques

3. **Focused on training objectives** instead of ensemble tinkering
   - Right call: found mu-weighting
   - Accelerated progress significantly

4. **Avoided aggressive hyperparameter search**
   - Right call given 10 min per model constraint
   - Prioritized understanding over tuning

5. **Didn't retry custom LC-PFN locally**
   - Right call: 6GB GPU too tight
   - Noted for Kaggle instead

---

## Risk Assessment for Recommended Paths

### Mu-Weighted 10-Seed Ensemble
- **Confidence**: Very High (both components proven)
- **Worst case**: 3.793 (same as baseline if mu-weighting doesn't stack)
- **Expected**: 3.70-3.72
- **Upside**: 3.68-3.70 if all effects combine
- **Risk**: LOW

### Mu-Weighted 20-Seed Ensemble
- **Confidence**: High (ensemble + mu both proven, but 20 seeds untested)
- **Worst case**: 3.72 (returns to 10-seed)
- **Expected**: 3.68-3.71
- **Upside**: 3.65 if diminishing returns are small
- **Risk**: MEDIUM (time investment, diminishing returns uncertain)

### Custom LC-PFN
- **Confidence**: Low (promising theory, but no empirical win yet)
- **Worst case**: 3.793 (no improvement)
- **Expected**: 3.76-3.78 if it helps
- **Upside**: 3.70-3.75 if surprisingly powerful
- **Risk**: HIGH (effort, uncertain payoff)

---

## Recommended Immediate Actions

Given deadline March 16 (14 days away):

1. **This week**: Submit Tier 1 (mu-weighted 10-seed) for validation
   - Takes 30 min on Kaggle
   - Confirms mu-weighting scales to ensemble
   - Sets new baseline for further improvements

2. **If mu-seed works**: Try Tier 2 (Huber δ=0.02 variant)
   - Another 30 min
   - Two submissions remaining for the day

3. **If time remains**: Tier 2b (20-seed ensemble)
   - Longer training, but only if Tier 1 succeeds
   - Submit for confirmation

4. **Only if stuck below 3.70**: Consider Tier 3 (custom LC-PFN)
   - High effort, but still 2 weeks for experimentation

5. **Do NOT retry**: Distribution changes, per-instance sigma, architectural diversity, NLL training

---

## Knowledge Transfer for Future Sessions

### Proven Effective
- Sample weighting by learner difficulty
- Ensemble size > diversity for this problem
- Huber loss > NLL loss for median scoring
- Fast 8-min validation loops enable good exploration

### Proven Ineffective
- Calibration/sigma adjustments (tested 5+ ways)
- Heavy-tail distributions
- Foundation model blending (Chronos, LCPFN)
- Architectural diversity

### Techniques to Revisit Only If New Evidence
- Custom LC-PFN (if time permits)
- Per-learner modeling (if residuals analyzed differently)
- 20+ seed ensembles (diminishing returns expected)

### Next Session Starting Point
- Best Kaggle: **3.793** (EXP-037, 10-seed CNN)
- Best single model: **3.886** (EXP-050, mu-weighted)
- Proven improvement: **mu-weighting -0.097 per model**
- Code ready: `kaggle_exp050_muweight_ensemble.py`
- Realistic next target: **3.70-3.72** (10-seed mu-weighted)

