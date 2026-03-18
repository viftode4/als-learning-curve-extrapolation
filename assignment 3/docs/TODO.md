# Assignment 3 — TODO

**Current best**: EXP-016 CNN, Kaggle **3.837**, local test 3.814
**Deadline**: Monday March 16, 23:55
**Full research & experiment tracker**: → see [`RESEARCH.md`](RESEARCH.md)
**Older experiment log**: → see [`EXPERIMENTS.md`](EXPERIMENTS.md)
**Assignment spec & tips**: → see `(assignment spec removed)` (Appendix A)

---

## Next Up — Prioritized

### 1. LC-PFN Native PMF Ensemble ⭐
- [ ] Extract raw `softmax(logits)` from LC-PFN (not mean → Gaussian)
- [ ] LC-PFN outputs BarDistribution PMF — map bins to our 1000-bin format
- [ ] Geometric mean blend: `α * log(CNN_pmf) + (1-α) * log(LCPFN_pmf)`
- [ ] Sweep α on cal set (try 0.90-0.99 CNN weight)
- **Why**: native PMF captures asymmetric uncertainty, not just Gaussian
- **Effort**: Low | **Risk**: Low

### 2. More CNN Seeds + Data Augmentation
- [ ] Train 7-10 EXP-016 CNN models (vs current 3)
- [ ] Add Gaussian noise on input y-values (σ_noise ∈ {0.002, 0.005})
- [ ] Random anchor masking (drop 1-3 random points from input)
- [ ] Evaluate ensemble improvement
- **Why**: more diversity → fewer large errors → lower median NLL
- **Effort**: Medium (2-3h training) | **Risk**: Very low

### 3. Train Custom LC-PFN on LCDB Data
- [ ] Fit parametric models (power-law, MMF4) to all 40200 training curves
- [ ] Build Gaussian mixture over fitted parameters as prior
- [ ] Train PFN transformer on synthetic curves from this prior
- [ ] Evaluate standalone + blend with CNN
- **Ref**: "From Epoch to Sample Size" paper — improves in 78% of cases
- **Effort**: High | **Risk**: Medium

### 4. GP on Residuals (Per-Learner)
- [ ] Compute CNN residuals per learner type on training set
- [ ] Features: curve_length, last_val, cnn_pred, slope
- [ ] Fit sparse GP per learner → per-instance sigma from GP variance
- [ ] Use GP sigma instead of global σ=0.011
- **Why**: principled uncertainty, assignment suggests this
- **Effort**: Medium | **Risk**: Medium

### 5. Chronos Foundation Model Ensemble
- [ ] Install `chronos-forecasting`
- [ ] Run Chronos on learning curves (need to handle short sequences)
- [ ] Extract PMF, blend with CNN
- **Why**: completely different model family → maximum diversity
- **Effort**: Medium | **Risk**: High (short sequences)

---

## Done — Results

| # | Idea | Exp | Result | Verdict |
|---|------|-----|--------|---------|
| ~~1~~ | Per-learner sigma | EXP-032A | 3.891 (+0.077) | WORSE, overfits |
| ~~2~~ | Frozen sigma head | EXP-033 | 4.578 (+0.764) | WORSE, σ too wide |
| ~~3~~ | Power-law + CNN ens | EXP-034 | 3.822 (+0.008) | WORSE, PL noisy |
| ~~4~~ | Mixture output | EXP-032B | 3.815 (+0.001) | Neutral |
| ~~5~~ | Quantile CNN | EXP-035 | 4.81 (+0.996) | WORSE |
| ~~6~~ | Conformal/residual PMF | EXP-036 | 3.814 (+0.000) | No improvement |
| ~~7~~ | Transformer size sweep | EXP-031 | 4.13–4.22 | All worse than CNN |
| ~~8~~ | Asymmetric Gaussian | EXP-036B | 4.185 (+0.371) | WORSE |
| ~~9~~ | KDE residual PMF | EXP-036A | 4.146 (+0.332) | WORSE |
| ~~10~~ | Mu-dependent sigma | EXP-036C | 3.814 (=) | No improvement |

---

## Rejected — DO NOT Re-try

- Per-sample learned sigma: overfits (EXP-012, EXP-019)
- NLL Phase 2 with unfrozen loc_head: always hurts (EXP-013, EXP-019)
- Per-learner sigma: overfits (confirmed 3x)
- Large transformer + direct PMF: 4.496 (EXP-022)
- KDE/empirical residual: heavy tails ruin it (EXP-036A)
- Quantile → PMF: terrible for NLL (EXP-035)
- Power-law ensemble: no diversity gain (EXP-034)

---

## Also Needed

- [ ] Submit pending CSV files to Kaggle (5/day limit)
- [ ] Write 1-page report (assignment requirement)
- [ ] Update EXPERIMENTS.md with EXP-022 through EXP-036
