# Session Analysis: Assignment 3 Research (Feb 28 - Mar 2, 2026)

## Quick Start

If you're continuing this work, start here:

1. **Read `ANALYSIS_COMPLETE.txt`** (2 min read)
   - Executive summary of outcomes
   - 16 experiments at a glance
   - Recommended next steps

2. **For detailed breakdown, read `SESSION_INSIGHTS.md`** (10 min read)
   - 6 major breakthroughs explained
   - Tier 1-4 recommendations with confidence levels
   - Mathematical floor analysis
   - Risk assessment

3. **For experiment details, read `EXPERIMENTS_REFERENCE.md`** (reference)
   - Quick reference table: EXP-016 through EXP-050
   - Individual notes on each major experiment
   - Local vs Kaggle correlation findings
   - Memory constraints encountered

4. **For timeline context, read `CONVERSATION_SUMMARY.md`** (reference)
   - Chronological walkthrough of 26-hour session
   - How discoveries evolved
   - User interactions and decisions

---

## Key Results Summary

### Score Progression
- **Starting**: 3.837 (EXP-016)
- **Current best**: **3.793** (EXP-037, 10-seed CNN)
- **Improvement**: -0.044 Kaggle points
- **Target**: 3.50-3.70 range

### Critical Discoveries

1. **Local test NLL ≠ Kaggle generalization**
   - EXP-037 was "worse" locally (3.884) but best on Kaggle (3.793)
   - More models = better unseen data generalization

2. **Mu-weighting is powerful: -0.097 per model**
   - Sample weighting by learner error rate
   - Validated on Kaggle (EXP-050: 3.886 single model)
   - Orthogonal to ensemble effects

3. **Homogeneous > Diverse ensembles**
   - 10 identical models (3.793) beat 12 diverse (3.812)
   - Architecture is already well-tuned
   - Focus on size, not diversity

4. **Calibration is not the bottleneck**
   - Tested 5+ approaches, never helps
   - Point prediction accuracy is what matters

5. **Techniques can catastrophically interfere**
   - Mu-weight + multi-anchor = +0.689 NLL worse!
   - Must validate combinations experimentally

### Experiments at a Glance

**Winners:**
- EXP-037: 10-seed CNN → 3.793
- EXP-047: Mu-weighting → -0.097 improvement
- EXP-048: Dense horizons → -0.077 improvement

**Failed:**
- EXP-042: Diverse 12-model → 3.812 (worse)
- EXP-046: Beta-NLL → all variants worse
- EXP-049A: Mu+multi-anchor → +0.689 catastrophic

---

## What's Ready to Try

### Tier 1: High Confidence (Ready Now)
**Mu-weighted 10-seed ensemble**
- Code: `experiments/kaggle_exp050_muweight_ensemble.py` (self-contained)
- Expected: 3.70-3.72 Kaggle (if additive)
- Time: 30 min on Kaggle T4
- Confidence: Very High

### Tier 2: Medium Confidence
**Huber δ=0.02 variant** (instead of 0.03)
- δ=0.02 showed -0.056 improvement
- Expected additional: -0.01 to -0.03
- Time: 40 min retrain
- Confidence: Medium

**20-seed ensemble**
- Expected: 3.68-3.71
- Diminishing returns but might help
- Time: 60-90 min

### Tier 3: Exploratory
**Custom LC-PFN on LCDB data**
- Not tried yet (too slow locally)
- Could provide architectural diversity
- Would need Kaggle to run efficiently
- Confidence: Low (theoretical promise only)

### NOT Recommended
- Distribution changes (Gaussian optimal)
- Per-instance sigma (overfits)
- Architectural diversity (proved worse)
- NLL training (sigma inflation)

---

## Mathematical Insights

**Current Performance:**
- NLL: 3.793 (median error ~0.015)
- Theoretical minimum (zero error, σ=0.011): 3.32
- Gap to perfect: 0.473 NLL units

**Target NLL 3.50:**
- Requires: 27% reduction in median error
- Needs: 3-4 orthogonal improvements
- Realistic: Possible with mu-weight + 20-seed + tuning

**Target NLL 3.00:**
- Would need: 99.7% error reduction
- Requires: Fundamental architectural rethinking
- Status: Unrealistic with current approach

---

## Efficiency Notes

**Training times (actual):**
- Single model: 8-15 min (70% data)
- 10-seed ensemble: 30 min on Kaggle T4, 80-120 min local GPU
- Kaggle submission: <5 min (if code ready)

**GPU Memory:**
- Local: 6GB (tight; needed workarounds for 85% data)
- Kaggle T4: 16GB (comfortable; recommended for ensemble training)

**What worked:**
- Fast 8-12 min validation loops
- Saving models for reuse (not retraining)
- Kaggle notebooks for long-running experiments

**What didn't:**
- Background task buffering (couldn't see stdout)
- Retraining baselines every experiment
- 85% data on 6GB GPU (memory OOM)

---

## Timeline of Discoveries

**Feb 28, 23:59** - Session starts with 4-phase improvement plan
- Starting point: EXP-016 at Kaggle 3.837

**Mar 1, 00:09** - EXP-039 (LCPFN native PMF)
- Result: No help vs Gaussian, rejected

**Mar 1, 00:17** - EXP-040 (Chronos integration)
- Result: Marginal -0.005, submitted (3.842)

**Mar 1, 03:59** - EXP-037 finishes (10-seed CNN)
- Result: **Kaggle 3.793 — new best!**
- Key insight: Local test ≠ Kaggle (worse local, better Kaggle)

**Mar 1, 18:37** - EXP-042 finishes (12-model diverse)
- Result: 3.812 — worse than 10 identical
- Key insight: Diversity doesn't help

**Mar 1, 22:15** - Shift to training objectives
- EXP-046, 047, 048 running

**Mar 1, 23:43** - EXP-047 mu-weighting complete
- Result: **-0.097 NLL improvement — biggest single-model win**

**Mar 2, 01:13** - EXP-049 combo tests
- Result: Mu+multi-anchor = **+0.689 catastrophic**

**Mar 2, 01:40** - EXP-050 single mu-weighted to Kaggle
- Result: 3.886 validates mu-weighting on real eval set

**Mar 2, 01:57** - Distribution analysis
- Result: Gaussian wins all alternatives

**Mar 2, 02:07** - Custom LC-PFN attempted locally (too slow)
- Status: Moved to Kaggle for future work

---

## Files in This Directory

### Summary Documents (Read These First)
- `ANALYSIS_COMPLETE.txt` — 2-page executive summary
- `SESSION_INSIGHTS.md` — Detailed actionable insights
- `EXPERIMENTS_REFERENCE.md` — Experiment reference table
- `CONVERSATION_SUMMARY.md` — Full timeline and context

### Code Ready to Use
- `experiments/kaggle_exp050_muweight_ensemble.py` — Self-contained Kaggle notebook
  - Trains 10 mu-weighted CNN models
  - Ready to paste into Kaggle kernel
  - Generates submission CSV

### Supporting Documentation
- `RESEARCH.md` — Full experiment tracker (EXP-001 through present)
- `TODO.md` — Prioritized next steps
- `EXPERIMENTS.md` — Older experiment log (EXP-001 through EXP-021)

---

## Recommended Action Plan

### Week 1 (This Week)
1. Submit Tier 1: 10-seed mu-weighted ensemble on Kaggle
   - Takes 30 min
   - Expected: 3.70-3.72
   - Confirms mu-weighting scales to ensemble level

2. If Tier 1 succeeds:
   - Try Tier 2: Huber δ=0.02 variant (40 min)
   - Or: 20-seed ensemble (60 min)

### Week 2-4 (If Tier 1 Insufficient)
1. Custom LC-PFN (if time permits)
   - High-effort but unexplored
   - Could provide 3-5% improvement

2. Hyper-parameter sweep
   - δ values, learning rates, etc.
   - Lower priority (history shows small gains)

### Contingency
- If stuck above 3.70: Consider Tier 3 strategies
- Deadline: March 16 (14 days from session end)
- Current best submission: 3.793
- Safe target: 3.70-3.72 (via Tier 1)

---

## Questions Answered by This Analysis

**Q: Why did 10-seed beat 3-seed on Kaggle but not locally?**
A: Ensemble variance reduction on unseen data. Local test split is small/misleading. Larger ensembles generalize better to truly new data.

**Q: Why did diverse 12-model ensemble lose to homogeneous 10-model?**
A: CNN architecture already well-tuned. Variation adds noise, not useful diversity. Identical high-quality models > fewer diverse models.

**Q: Why doesn't better calibration help?**
A: We're scored on median NLL (sharp for easy cases). Sigma-based adjustments don't improve point predictions, which is what matters.

**Q: Why does mu-weighting work so well?**
A: Different learners have vastly different difficulties (μ from 0.007 to 0.018). Upweighting hard learners improves predictions across the full range. Generalizes well.

**Q: Why do mu-weight + multi-anchor fail together?**
A: Multi-anchor changes gradient distribution (4 heads vs 1). Mu-weighting amplifies those different gradients, causing interference. Not all improvements are orthogonal.

---

## For Next Session

**Start here:**
1. Read `ANALYSIS_COMPLETE.txt` (2 min)
2. Decide: Tier 1 ready to go, or explore first?
3. Use `SESSION_INSIGHTS.md` to pick strategy (Tier 1/2/3)
4. Use `EXPERIMENTS_REFERENCE.md` for experiment details

**Code to use:**
- `experiments/kaggle_exp050_muweight_ensemble.py` (Tier 1, ready now)
- `experiments/exp047_muweight.py` (Tier 1, reference)
- Rest are Tier 2/3, listed in `SESSION_INSIGHTS.md`

**Key numbers to remember:**
- Best Kaggle: 3.793 (10-seed)
- Best single-model improvement: -0.097 (mu-weighting)
- Expected next best: 3.70-3.72 (Tier 1)
- Ambitious target: 3.50 (needs 3-4 breakthroughs)

---

## Document Map

```
README_SESSION_ANALYSIS.md (you are here)
├── Quick Start
├── Key Results
├── What's Ready to Try
├── Detailed Reference Documents
│   ├── ANALYSIS_COMPLETE.txt ← 2-page summary
│   ├── SESSION_INSIGHTS.md ← Actionable intel
│   ├── EXPERIMENTS_REFERENCE.md ← Experiment details
│   └── CONVERSATION_SUMMARY.md ← Full timeline
└── Code Ready
    └── experiments/kaggle_exp050_muweight_ensemble.py
```

Start with `ANALYSIS_COMPLETE.txt`, then pick a summary document based on what you need.

---

**Analysis completed**: March 3, 2026
**Conversation span**: Feb 28 23:59 - Mar 2 02:07 (26 hours, 148+ turns, 6676 lines)
**Experiments analyzed**: 16 major + 50+ sub-variants
**Key files generated**: 4 summary documents + code references

