# Experiments Reference: Session Mar 1-2, 2026

## Quick Reference Table

| EXP | Name | Type | Models | Local NLL | Local MAE | Kaggle | Status | Key Finding |
|-----|------|------|--------|-----------|-----------|--------|--------|-------------|
| 016 | Baseline CNN | Ensemble | 3 | 3.814 | 0.024 | **3.837** | Baseline | Initial best |
| 037 | 10-Seed CNN | Ensemble | 10 | 3.884 | 0.0236 | **3.793** | ✓ NEW BEST | More identical models > diversity |
| 038 | Augmented CNN | Ensemble | 5 | 3.759 cal / 3.823 test | 0.0225 | 3.844 | ✓ | Best MAE but worse Kaggle |
| 039 | LCPFN Native PMF | Ensemble | CNN+PFN | — | — | — | ✗ | Native PMF better alone (+0.5 NLL), ensemble +0.002 worse |
| 040 | CNN + Chronos | Ensemble | CNN+Chronos | 3.767 | — | 3.842 | ✓ | Chronos helps -0.005 single model |
| 041 | 016+038 Combo | Ensemble | 8 | 3.819 | 0.0225 | 3.844 | ✓ | Good combo but not best |
| 042 | 12-Model Diverse | Ensemble | 12 | 3.866 | 0.0235 | 3.812 | ✗ | Diversity didn't help vs 10 identical |
| 043 | NLL Training | Single | 1 | ~3.95+ | — | — | ✗ | NLL objective inflates sigma |
| 044 | Two-Phase Sigma | Single | 1 | — | — | — | ✗ | Unfreezing head degrades predictions |
| 045 | Multi-Anchor (w=0.5) | Single | 1 | 3.914 | 0.0249 | — | ✓ | -0.069 NLL improvement |
| 046 | Beta-NLL | Single | 4 variants | ~4.23+ | 0.0308 | — | ✗ | All variants worse, MAE hurt |
| 047 | Mu-Weighting | Single | 1 (5 weights tested) | **3.886** | 0.0248 | — | ✓ BEST | **-0.097 NLL improvement** |
| 048 | Dense Horizons | Single | 5 variants | **3.906** (best B) | — | — | ✓ | -0.077 NLL improvement (B) |
| 049 | Combo Tests | Single | 7 variants | Various | Various | — | Mixed | Mu+Multi-anchor **CATASTROPHIC** (+0.689) |
| 050 | Single Mu-Weight | Single | 1 | 3.899 | 0.0242 | **3.886** | ✓ | Validates mu-weighting on Kaggle |

## Detailed Experiment Notes

### EXP-037: 10-Seed CNN (NEW BEST)
**Key Discovery**: Local test NLL worse but Kaggle score better
- 10 models, different random seeds only (no architecture variation)
- Local test: 3.884 (worse than baseline 3.814)
- **Kaggle: 3.793** (44 points better than 3.837!)
- Lesson: Larger ensembles reduce variance on truly unseen data
- GPU contention during training (some models ~25 min instead of 12 min)

### EXP-042: 12-Model Diverse (FAILED TO BEAT 037)
**Lesson**: Diversity doesn't help if baseline is already good
- Diverse architectures: 64/96 channels, 3-5 ResBlocks, k=3/5/7
- 3-channel input (raw + slope + curvature derivatives)
- 85% training data (more than exp037's 70%)
- Local NLL better: 3.866 (vs 3.884 for exp037)
- **Kaggle: 3.812** — still worse than exp037's 3.793
- Confirms: identical high-quality models > architecturally diverse

### EXP-045: Multi-Anchor Auxiliary Loss
**Motivation**: More self-supervision through multi-scale targets
- Predict +4, +8, +12, +16 anchors as auxiliary targets
- Weight sweep: 0.1 → 0.3 → 0.5 → 1.0
- Best (w=0.5): NLL 3.914 (-0.069 vs 3.983 baseline)
- Improves backbone features, works on single models
- **Problem**: Combines catastrophically with mu-weighting

### EXP-047: Sample Weighting by Error Rate (MU-WEIGHTING)
**The Breakthrough**: +0.097 improvement, best single-model technique
- Weight each training sample by learner's error rate (μ)
- Learners have μ from 0.007 (very easy) to 0.018 (very hard)
- Upweight hard learners (μ > 0.2)
- Result: Better predictions on hard learners, stable generalization
- **Single model NLL: 3.886** (-0.097 vs 3.983)
- Validated on Kaggle (EXP-050): 3.886 on single model
- **Kaggle improvement confirmed**: -0.009 vs baseline single model

### EXP-048: Dense Horizons
**Alternative to multi-anchor**: Different time step spacing
- Predict +1, +2, +4, +8, +16 instead of +4, +8, +12, +16
- Best variant (w=0.5): NLL 3.906 (-0.077 improvement)
- Fills in gaps at early time steps
- Not as good as mu-weighting but still useful

### EXP-049A: Mu-Weight + Multi-Anchor (CATASTROPHIC)
**Critical Finding**: Techniques can catastrophically interfere
- Combined the two best single-model improvements
- Expected: ~-0.166 NLL (additive)
- **Actual: +0.689 NLL (NLL 4.672)** — 0.856 worse than baseline!
- Reason: Multi-anchor changes gradient distribution, mu-weighting amplifies conflicts
- Lesson: Cannot blindly combine improvements

### EXP-049B: Huber δ Sweep
**Finding**: δ=0.02 better than current δ=0.03
- δ=0.01: 3.944 (-0.039)
- **δ=0.02: 3.927 (-0.056)** ← Better than 0.03
- δ=0.03: baseline 3.983
- δ=0.05: 3.964 (-0.019)
- δ=0.10: 3.965 (-0.018)
- Huber loss (MAE proxy) is most robust objective

### Distribution Analysis (Non-Training)
**Tested alternative PMF distributions**:
- Gaussian: 3.884 (baseline)
- Student-t (df=50): 3.893 (+0.008)
- Gaussian+Laplace mix: 3.895 (+0.010)
- Gaussian mixture: 3.905 (+0.021)
- Logistic: 3.961 (+0.077)
- Laplace: 4.151 (+0.266)

**Key insight**: Gaussian wins because we score on **median** NLL
- Gaussian sharpest around median (good for 50% easy cases)
- Laplace better for mean NLL (helps 50% hard cases)
- Conclusion: No distribution helps with median metric

### Adaptive Sigma Experiments (Non-Training)
**Tested per-instance uncertainty mapping**:
- Ensemble disagreement → σ: no improvement
- Adaptive sharp/wide Gaussian by confidence: -0.001 (noise)
- Geometric mean per-model PMFs: +0.011 (worse)
- Arithmetic mean per-model PMFs: +0.113 (much worse)

**Conclusion**: Global σ=0.011 is theoretically optimal, confirmed 4th time

---

## Validation Strategy Results

### Local vs Kaggle Correlation
| Experiment | Local NLL | Kaggle Score | Gap | Note |
|------------|-----------|--------------|-----|------|
| EXP-016 | 3.814 | 3.837 | +0.023 | Baseline |
| EXP-037 | 3.884 | **3.793** | -0.091 | REVERSE gap! Local worse but Kaggle better |
| EXP-038 | 3.823 | 3.844 | +0.021 | Normal |
| EXP-042 | 3.866 | 3.812 | -0.054 | Decent generalization |

**Key Finding**: Larger ensembles generalize better on unseen data despite overfitting locally.

---

## Techniques Ranked by Efficiency

### High Impact (>-0.05 per model)
1. **Mu-weighting**: -0.097 NLL, 0 training cost (just reweight samples)
2. **Dense horizons**: -0.077 NLL, minimal cost
3. **Multi-anchor aux**: -0.069 NLL, minor cost (4 extra output heads)

### Medium Impact (-0.03 to -0.05)
4. Focal-like weighting: -0.062 NLL
5. Huber δ=0.02: -0.056 NLL

### Failed Techniques
- NLL training: +0.05+ (worse)
- Beta-NLL: WORSE (all variants)
- Per-learner sigma: +0.062 (overfits)
- Per-instance sigma: 0.000 (noise)
- Heavy-tail distributions: +0.03 to +0.27 (worse)

---

## Recommended Action Items (As of Mar 2, 02:07)

1. **✓ COMPLETED**: Validate mu-weighting on Kaggle (EXP-050: 3.886)
2. **NEXT**: Train 10-seed mu-weighted ensemble on Kaggle
   - Code ready: `kaggle_exp050_muweight_ensemble.py`
   - Expected: ~3.78-3.79 (if mu improves by ~0.09 like ensemble does)
   - Time: ~30 min on T4, ~80 min on P100

3. **OPTIONAL**: Custom LC-PFN on LCDB data
   - Not tried yet, complex but promising
   - Transformer trained on real curves + learner embeddings
   - Could provide architectural diversity
   - Time: ~10-15 min per training (better on Kaggle)

4. **RISKY**: Huber δ=0.02 with 10 seeds
   - δ=0.02 better than current δ=0.03 (-0.056)
   - Could combine with mu-weighting without catastrophe (unlike multi-anchor)
   - But delta change is small, ensemble variance reduction might matter more

---

## Resource Timeline

- **Feb 28 23:59** - Session start with 4-phase plan
- **Mar 1 00:09** - EXP-039 complete (LCPFN PMF, rejected)
- **Mar 1 00:17** - EXP-040 complete (Chronos, 3.842)
- **Mar 1 00:30** - EXP-037 & EXP-038 training started in parallel
- **Mar 1 03:59** - Both complete, exp037 shows 3.793 Kaggle! 🎉
- **Mar 1 11:00** - Submission sprint, mu-weighting research begins
- **Mar 1 15:20** - EXP-042 memory OOM issues, need feature engineering redesign
- **Mar 1 18:37** - EXP-042 complete (3.812, worse than 3.793)
- **Mar 1 18:40** - Shift focus to training objectives: NLL, Beta-NLL, sample weighting
- **Mar 1 22:15** - EXP-046, 047, 048 running in background (~90 min)
- **Mar 1 23:43** - EXP-047 (mu-weighting) complete: **-0.097 NLL improvement**
- **Mar 2 01:13** - EXP-049 combo tests complete, mu+multi-anchor catastrophic
- **Mar 2 01:40** - EXP-050 single mu-weighted model submitted to Kaggle: 3.886
- **Mar 2 01:57** - Distribution analysis: Gaussian wins all, others hurt median NLL
- **Mar 2 02:02** - Custom LC-PFN training attempted (too slow locally, moved to Kaggle)

---

## Memory Constraints Encountered

- **Feb 28**: Initial training ran successfully with 70% data split
- **Mar 1 12:40**: EXP-042 OOM on 85% data + 3-channel input with 128 channels
  - Solution: Drop 128-channel config, cap at 96 channels
- **Mar 1 13:10**: Another OOM during dataset building (~1M examples)
  - Solution: Compute slope/curvature on-the-fly instead of pre-computing
  - Result: Success with capped multi_truncate=20
- **Mar 2 02:06**: Custom LC-PFN transformer too slow locally (variable-length context)
  - Solution: Move to Kaggle notebook where 16GB VRAM available

**Lesson**: 6GB VRAM local GPU is tight for ensemble training; Kaggle T4 (16GB) highly recommended.

