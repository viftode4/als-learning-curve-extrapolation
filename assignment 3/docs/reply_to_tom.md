Hi Tom,

Thanks for reaching out! Here's everything I tried with LC-PFN and my overall approach:

**LC-PFN experiments:**
1. **Pretrained weights only** (EMSIZE512_NLAYERS12_NBUCKETS1000) — standalone NLL around 5.3 with ~18% catastrophic failures. I tried both mean→Gaussian conversion and native BarDistribution PMF extraction (remapping the non-uniform bins to a uniform 1000-bin grid via CDF interpolation). Blending with CNN at α=0.95/0.05 gave only a marginal local improvement (~3.834 vs 3.842). I never fine-tuned the pretrained weights.

2. **Custom PFN trained from scratch** — 6-layer transformer (d=256, 4 heads, 3.56M params) with BarDistribution cross-entropy loss, trained for 5000 steps on the competition data. Reached cal NLL ~3.96 — much better than pretrained but still below even a single CNN (Kaggle 3.886). Blending with CNN improved cal NLL by −0.103, but actually hurt on Kaggle (3.814 vs 3.786), which suggests the PFN overfits to calibration-set patterns.

**Note on data splits:** In my local experiments the custom PFN was trained on only ~70% of the data (3-way split: 70/15/15), while the CNN used 90%. In the Kaggle submission both shared the same 90/10 split, and the PFN blend still hurt — so more data alone didn't close the gap. The CNN's inductive bias (local 1D convolutions) seems fundamentally better suited for these short sequences (5–50 points) than a transformer architecture.

**My best approach (Kaggle 3.742):**
- 1D ResNet CNN: 4 residual blocks, 64 channels, kernel size 5, learner embedding
- Delta prediction (predict y_target − last_observed instead of absolute value)
- Huber loss (δ=0.02) with mu-weighting (2× weight for y>0.2, 3× for y>0.4)
- 10-seed ensemble, mean of predictions
- Truncated Gaussian PMF with global σ=0.011 calibrated on a holdout set
- Multi-truncation data augmentation (~20 random truncation points per curve)

**Key findings across 55 experiments:**
- NLL-based training always degrades point predictions (tested 6 times: heteroscedastic, MDN, Beta-NLL, two-phase)
- Global sigma is provably near-optimal — conformal analysis showed the 50th percentile of |residuals| matches σ=0.011 exactly, which aligns with the median NLL metric
- Transformers were categorically worse than CNN across all scales tested (XS through XL)
- Per-learner sigma overfits every time (tested 4 times)
- Mu-weighting was the best single-model improvement (−0.097 NLL) — most residual mass is in the heavy tail (kurtosis=21.7), so upweighting hard curves helps

Would love any insights you might have, especially on why the pretrained LC-PFN struggles here and whether fine-tuning it could help!

Best,
Vlad
