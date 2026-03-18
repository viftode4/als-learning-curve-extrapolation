# Learning Curve Extrapolation via Neural Ensembles

**Course**: DSAIT4025 — Alternative Learning Strategies, TU Delft
**Student**: Vlad Iftode (Group 3)
**Competition**: Performance Prediction via Learning Curves
**Best Kaggle Score**: **3.742 NLL** (public leaderboard) — top 3 finish

---

## The Problem

Given partial learning curves from the [LCDB-11 dataset](https://arxiv.org/abs/2505.15657), predict the error rate **16 anchor points ahead** as a probability distribution (PMF over 1,000 bins). Scored by **median Negative Log-Likelihood (NLL)**.

- **Training data**: 40,200 curves x 137 anchor points (12 learner types, 11 UCI datasets)
- **Evaluation data**: 1,000 held-out curves with hidden future anchors
- **Anchor spacing**: Geometric sequence: `ceil(16 * 2^(n/8))` for n=0..136

## Final Solution

**10-seed mu-weighted ResNet CNN ensemble** with calibrated truncated Gaussian output.

| Component | Detail |
|-----------|--------|
| Architecture | 1D ResNet CNN: 4 residual blocks, 64 channels, kernel=5 |
| Input | Last 50 anchor values (nan-padded), learner ID embedding |
| Output | Delta prediction (target - last_observed) |
| Loss | Huber loss (delta=0.02) with mu-weighting |
| Ensemble | 10 models, different random seeds, predictions averaged |
| PMF | Truncated Gaussian with globally calibrated sigma=0.011 |
| Training | AdamW + OneCycleLR, 40 epochs, early stopping |
| Time | ~3 min/model on T4 GPU, ~30 min total |

### Why This Works

1. **Delta prediction** captures relative movement better than absolute values
2. **Mu-weighting** upweights hard samples (high error rate learners), improving on diverse learner types
3. **Homogeneous ensemble** (10 identical architectures, different seeds) reduces variance on unseen data
4. **Global sigma** = 0.011 is provably optimal (confirmed by conformal prediction analysis)
5. **Huber loss** (delta=0.02) is robust to the heavy-tailed error distribution (kurtosis=21.7)

---

## AI-Assisted Workflow

> See [AI_WORKFLOW.md](AI_WORKFLOW.md) for the full detailed explanation.

This project used **Claude Code** (Anthropic's CLI agent) as a collaborative AI assistant throughout development. No HPC cluster was needed — all work ran on a laptop GPU (6GB) and Kaggle T4 notebooks.

### How It Worked

```
Human decides strategy          AI implements & analyzes
         |                              |
    "Try CNN with delta           Writes experiment code,
     prediction and Huber         trains model, analyzes
     loss"                        results, suggests next
         |                        experiments
         v                              |
    Reviews results,              Returns: "NLL improved
    picks next direction          from 3.89 to 3.81,
         |                        delta prediction helps.
         v                        Sigma=0.011 optimal."
    "Scale to 10-seed                   |
     ensemble, add                      v
     sample weighting"            Implements, trains,
                                  generates submission
```

### The Workflow in Practice

1. **Research phase**: AI searches literature, reads lecture notes, identifies promising approaches
2. **Rapid prototyping**: Human describes idea -> AI writes experiment script -> runs on GPU -> analyzes results
3. **Iterative refinement**: ~60 experiments over 4 sessions, each building on previous findings
4. **Systematic tracking**: AI maintains experiment logs with scores, key takeaways, and rejected approaches
5. **Final optimization**: Best techniques combined and validated on Kaggle

### Key Numbers

| Metric | Value |
|--------|-------|
| Total experiments | 58+ named, 50+ sub-variants |
| Session time | ~30 hours across 4 sessions |
| Compute | Laptop 6GB GPU + Kaggle T4 |
| Score progression | 4.409 -> 3.895 -> 3.837 -> 3.793 -> **3.742** |
| Techniques tested | Power-law, kNN, CNN, Transformer, GP, LC-PFN, Chronos |

---

## Score Progression

| Phase | Experiment | Method | Kaggle NLL | Key Insight |
|-------|-----------|--------|-----------|-------------|
| 1 | EXP-002 | Power-law fit | 4.409 | Parametric baseline |
| 2 | EXP-004 | Power-law + linear ensemble | 4.206 | Ensemble helps |
| 3 | EXP-011 | ResNet CNN | 3.895 | CNN learns generalizable features |
| 4 | EXP-016 | CNN + delta prediction, 3-seed | 3.837 | Delta prediction is key |
| 5 | EXP-037 | 10-seed CNN ensemble | 3.793 | More seeds = less variance |
| 6 | EXP-054 | 10-seed + mu-weighting | 3.786 | Sample weighting helps |
| 7 | **EXP-055** | **10-seed mu-weighted, Huber d=0.02** | **3.742** | **Best combination** |

### What Didn't Work (and Why)

| Approach | Result | Reason |
|----------|--------|--------|
| kNN extrapolation | 5.138 Kaggle | Overfits to training curve patterns |
| Transformer models | 4.05-4.50 | Less effective than CNN on short sequences |
| Per-learner/per-sample sigma | Worse | Overfits with only 12 learner types |
| NLL-optimized training | Worse | Model learns to inflate sigma (hedging) |
| Heavy-tail distributions | Worse | Laplace/Student-t hurt median NLL |
| Foundation models (Chronos, LC-PFN) | Neutral | Pre-trained priors don't match LCDB |
| Diverse 12-model ensemble | 3.812 | Diversity adds noise; homogeneous is better |
| Mu-weight + multi-anchor combo | +0.689 worse | Catastrophic interference between techniques |

---

## Repository Structure

```
assignment 3/
|
|-- src/                              Core library
|   |-- data.py                       Data loading, anchors, splits
|   |-- evaluate.py                   NLL evaluation, PMF discretization
|   |-- fast_knn.py                   GPU-accelerated kNN and PMF generation
|   |-- models.py                     Power-law parametric models
|   +-- submit.py                     Submission CSV formatting
|
|-- experiments/                      All experiment scripts (58+)
|   |-- exp016_delta_ensemble.py      Base CNN (delta prediction, 3-seed)
|   |-- exp037_big_ensemble.py        10-seed ensemble
|   |-- exp047_sample_weight.py       Mu-weighting discovery
|   |-- kaggle_exp054_combined.py     Final Kaggle notebook (CNN + PFN)
|   |-- exp055_weights.pt             Best model weights (10 CNN models)
|   +-- ...                           50+ other experiments
|
|-- submissions/                      All Kaggle submission CSVs
|-- figures/                          Report visualizations
|-- kaggle_output/                    Kaggle execution logs and outputs
|
|-- RESEARCH.md                       Full experiment tracker with analysis
|-- EXPERIMENTS.md                    Detailed experiment log
|-- AI_WORKFLOW.md                    AI-assisted development workflow
|-- requirements.txt                  Python dependencies
|-- report.pdf                        Final report
|-- report.tex                        Report LaTeX source
|-- (assignment spec removed)                   Assignment specification
|
+-- docs/                             Session analysis & planning docs
    |-- SESSION_INSIGHTS.md           Strategic recommendations
    |-- CONVERSATION_SUMMARY.md       Full session timeline
    +-- ...                           Other analysis documents
```

### Key Experiment Files

| File | What It Does | Kaggle Score |
|------|-------------|-------------|
| `exp016_delta_ensemble.py` | Introduces delta prediction + 3-seed ensemble | 3.837 |
| `exp037_big_ensemble.py` | Scales to 10-seed ensemble | 3.793 |
| `exp047_sample_weight.py` | Discovers mu-weighting (-0.097 NLL per model) | — |
| `kaggle_exp054_combined.py` | Full pipeline: PFN + 10-seed mu-weighted CNN | 3.786 |
| `exp055_weights.pt` | Saved weights for best submission (3.742) | 3.742 |

---

## How to Reproduce

### Requirements

```
Python 3.10+
torch>=2.0
numpy>=1.24
scipy>=1.10
h5py>=3.8
pandas>=2.0
matplotlib>=3.7
```

### Training from scratch

```bash
# Runs on Kaggle T4 (~50 min) or local GPU (~2 hours)
python experiments/kaggle_exp054_combined.py
```

This trains:
1. Custom LC-PFN transformer (~15 min)
2. 10 mu-weighted CNN models (~30 min)
3. Calibrates sigma and generates submission CSV

### Inference with saved weights

```python
import torch
# Load the 10-model ensemble + calibrated sigma
ckpt = torch.load('experiments/exp055_weights.pt', map_location='cpu', weights_only=False)
# Contains: cnn_states (10 models), cnn_sigma, cnn_seeds, etc.
# See kaggle_exp054_combined.py for CurveNet architecture and inference loop
```

---

## Key Findings

### 1. Calibration is NOT the bottleneck — point prediction quality is

We tested 5+ distribution families (Gaussian, Laplace, Student-t, KDE, conformal). Global sigma=0.011 is provably optimal. Improvement only comes from better point predictions.

### 2. Local validation NLL != Kaggle generalization

EXP-037 had worse local NLL (3.884) but best Kaggle score (3.793). Larger ensembles reduce variance on truly unseen data, even if local metrics don't show it.

### 3. Mu-weighting is the most powerful single technique

Weighting samples by learner error rate (high-error = harder = more weight) improved single-model NLL by 0.097. This is orthogonal to ensemble effects.

### 4. Techniques can catastrophically interfere

Mu-weighting alone: -0.097. Multi-anchor alone: -0.077. Combined: **+0.689 worse**. Always validate combinations empirically.

### 5. Homogeneous ensembles beat diverse ones

10 identical CNN models (different seeds) scored 3.793. A diverse 12-model ensemble (different architectures) scored 3.812. When the base model is well-tuned, diversity adds noise.

---

## Mathematical Analysis

| Metric | Value |
|--------|-------|
| Current best NLL | 3.742 |
| Theoretical minimum (zero error, sigma=0.011) | 3.32 |
| Gap to perfection | 0.42 NLL |
| Median absolute error | 0.0055 |
| Error kurtosis | 21.7 (extremely heavy-tailed) |

Most predictions are excellent (median |error| = 0.0055), but ~13% of predictions have |error| > 0.05, creating a heavy tail that dominates the metric.

---

## References

1. [LC-PFN: Efficient Bayesian Learning Curve Extrapolation (NeurIPS 2023)](https://arxiv.org/abs/2310.20447)
2. [From Epoch to Sample Size: Data-driven Priors (AutoML 2024)](https://openreview.net/forum?id=neEKHQDTHV)
3. [Faithful Heteroscedastic Regression (Stirn et al. 2023)](https://arxiv.org/abs/2212.09184)
4. [LCDB 1.1: Learning Curves Are More Ill-Behaved (2025)](https://arxiv.org/abs/2505.15657)
5. [Scaling GPs for LC Prediction (NeurIPS 2024)](https://arxiv.org/abs/2410.09239)
6. [Chronos: Time Series Foundation Model (Amazon)](https://github.com/amazon-science/chronos-forecasting)
