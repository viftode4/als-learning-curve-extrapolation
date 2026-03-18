# AI-Assisted Experiment Workflow

> This document explains how AI tools were used to run ~60 experiments for the learning curve extrapolation competition. Written for anyone interested in deploying similar workflows in ML research.

---

## Overview

The entire project was developed using **Claude Code** (Anthropic's CLI-based AI coding agent) as a collaborative partner. The human provided strategic direction; the AI handled implementation, analysis, and bookkeeping.

**No HPC cluster was used.** All compute ran on:
- A laptop with a 6GB NVIDIA GPU (local experiments, ~8-15 min/model)
- Kaggle T4 notebooks (final submissions, ~3 min/model)

---

## The Human-AI Loop

```
                    +------------------+
                    |   Human decides  |
                    |   what to try    |
                    +--------+---------+
                             |
                    "Try mu-weighting with
                     Huber loss delta=0.02"
                             |
                             v
                    +------------------+
                    |   AI implements  |
                    |   experiment     |
                    +--------+---------+
                             |
              Writes Python script, defines
              model architecture, training
              loop, evaluation pipeline
                             |
                             v
                    +------------------+
                    |   GPU trains     |
                    |   the model      |
                    +--------+---------+
                             |
              8-15 min on laptop GPU
              or 3 min on Kaggle T4
                             |
                             v
                    +------------------+
                    |   AI analyzes    |
                    |   results        |
                    +--------+---------+
                             |
              Computes NLL, compares to
              baselines, identifies patterns,
              suggests next experiments
                             |
                             v
                    +------------------+
                    |   Human reviews  |
                    |   & steers       |
                    +------------------+
                             |
                    Picks next direction
                    based on results
                             |
                    (loop repeats)
```

### What the Human Did

- **Strategic decisions**: Which approaches to try, which to abandon
- **Domain knowledge**: Interpreting results in context of the competition metric
- **Quality control**: Reviewing AI-generated code for correctness
- **Risk assessment**: Deciding when to submit to Kaggle (5/day limit)

### What the AI Did

- **Code generation**: Writing experiment scripts from high-level descriptions
- **Literature search**: Finding relevant papers, checking lecture notes
- **Data analysis**: Computing metrics, residual analysis, error distributions
- **Experiment tracking**: Maintaining logs with scores, takeaways, rejected approaches
- **Documentation**: Writing session summaries, research notes, README files
- **Debugging**: Fixing training issues, compatibility problems, numerical errors

---

## Session Structure

The project spanned **4 main sessions** over ~2 weeks:

### Session 1: Foundation (Feb 27, ~8 hours)
- Explored parametric baselines (power-law, ensembles)
- Built CNN architecture from scratch
- Discovered delta prediction trick
- **Result**: 4.409 -> 3.837 NLL (5 experiments)

### Session 2: Deep Exploration (Feb 28 - Mar 2, ~26 hours)
- Tested transformers, foundation models, calibration methods
- Trained 10-seed ensemble
- Systematic ablation of sigma estimation approaches
- **Result**: 3.837 -> 3.793 NLL (40+ experiments)

### Session 3: Technique Discovery (Mar 3-5, ~6 hours)
- Discovered mu-weighting (sample weighting by error rate)
- Tested technique combinations
- Found catastrophic interference between mu-weight + multi-anchor
- **Result**: 3.793 -> 3.786 NLL + key technique validated

### Session 4: Final Push (Mar 6-9, ~4 hours)
- Combined best techniques: 10-seed + mu-weighting + Huber d=0.02
- Calibrated and submitted final model
- **Result**: 3.786 -> **3.742** NLL (final best)

---

## Experiment Velocity

The AI-assisted workflow enabled much faster iteration than manual coding:

| Task | Manual Estimate | With AI |
|------|----------------|---------|
| Write experiment script | 30-60 min | 2-5 min |
| Analyze results & compute metrics | 15-30 min | 1-2 min |
| Literature search for technique | 1-2 hours | 5-10 min |
| Update experiment log | 10-15 min | Automatic |
| Debug training issues | 30-60 min | 5-15 min |

This ~10x speedup in the code-analyze loop is what made 60 experiments feasible in ~30 hours of work. The bottleneck shifted from "writing code" to "waiting for GPU training" and "deciding what to try next."

---

## Concrete Example: How One Experiment Happens

Here's how EXP-047 (mu-weighting discovery) went:

**Human**: "The residual analysis shows high-error learners are harder to predict. What if we weight training samples by their error rate?"

**AI**:
1. Reads the residual analysis from EXP-036
2. Designs a weighting scheme: `w[mu > 0.2] = 2.0, w[mu > 0.4] = 3.0`
3. Writes `exp047_sample_weight.py` (~150 lines)
4. Modifies the training loop to apply per-sample weights to Huber loss
5. Trains model, evaluates on cal set

**Result**: NLL improved by 0.097 (single biggest improvement of any technique)

**Human**: "Great. Does this combine with ensembling?"

**AI**:
1. Writes `kaggle_exp050_muweight_ensemble.py` (combines mu-weighting with 10-seed ensemble)
2. Adds sigma calibration sweep
3. Generates Kaggle submission format

**Human**: Submits to Kaggle -> validates improvement.

---

## Tools Used

### Claude Code (Primary)

- **What**: Anthropic's CLI agent for software engineering
- **How**: Conversational interface where you describe what you want and the AI writes/runs code
- **Strengths**: Fast code generation, context-aware suggestions, tracks conversation history
- **Limitations**: Can't directly interact with Kaggle; human handles submissions

### Kaggle Notebooks (Compute)

- **What**: Free T4 GPU notebooks for training and submission
- **How**: Copy experiment script -> run as Kaggle notebook -> download submission CSV
- **Strengths**: Free GPU, direct submission integration
- **Limitations**: 5 submissions/day, ~12 hour runtime limit

### Local GPU (Fast Iteration)

- **What**: Laptop with 6GB NVIDIA GPU
- **How**: Run experiment scripts locally for quick validation before committing to Kaggle
- **Strengths**: Instant feedback (8-15 min/model), no daily limits
- **Limitations**: Slower than T4, limited VRAM

---

## What Made This Workflow Effective

### 1. Systematic Tracking

Every experiment was logged with:
- Method description
- Local validation NLL
- Kaggle NLL (when submitted)
- Key takeaway
- Whether it beat the baseline

This prevented re-trying failed approaches and made it easy to identify patterns across experiments.

### 2. Fail Fast, Learn Always

Most experiments (35+) made things worse or showed no improvement. But each failure produced a documented insight:
- "Per-learner sigma overfits" (confirmed 3 times before marked as rejected)
- "NLL-optimized training degrades point predictions" (confirmed 2 times)
- "Calibration is not the bottleneck" (confirmed 5+ times)

### 3. Build on What Works

Each improvement was incremental and validated:
1. Power-law baseline (4.409)
2. +CNN architecture (3.895) — keep CNN
3. +Delta prediction (3.837) — keep delta
4. +More seeds (3.793) — keep 10-seed
5. +Mu-weighting (3.786) — keep weighting
6. +Huber d=0.02 (3.742) — keep everything

### 4. Validate Combinations

The catastrophic interference between mu-weighting and multi-anchor (+0.689 NLL worse) taught us that techniques that work individually may fail when combined. Every combination was empirically validated.

---

## How to Replicate This Workflow

For anyone wanting to use AI-assisted ML experimentation:

### 1. Set Up the Loop

```
You: Describe the problem and current best approach
AI:  Understands context, suggests first experiments
You: Pick one to try
AI:  Writes code, you run it
You: Share results
AI:  Analyzes, suggests next step
```

### 2. Maintain an Experiment Log

Keep a table with: experiment ID, method, score, delta vs baseline, status. The AI can maintain this automatically if you ask it to.

### 3. Mark Rejected Approaches

Explicitly track what doesn't work and why. This prevents circular exploration and builds institutional knowledge.

### 4. Use Local Validation + Competition Submission

Run experiments locally first (fast, unlimited). Only use competition submissions for the most promising approaches.

### 5. Let the AI Handle Bookkeeping

The AI excels at:
- Writing boilerplate code (data loading, training loops, evaluation)
- Computing and comparing metrics
- Maintaining documentation
- Searching for relevant papers and techniques

This frees the human to focus on strategy and interpretation.

---

## Limitations and Honest Assessment

### What AI Was Good At
- Fast code generation and modification
- Systematic comparison of results
- Literature search and technique identification
- Documentation and tracking

### What AI Was NOT Good At
- Knowing when to stop exploring a dead end (human had to decide)
- Creative leaps (mu-weighting idea came from human analyzing residuals)
- Understanding competition-specific nuances (Kaggle submission limits, scoring quirks)
- Hardware-aware optimization (VRAM limits, training time estimates)

### What Could Be Improved
- **More autonomous experimentation**: The AI could propose AND run experiments without human approval for low-risk variations (hyperparameter sweeps)
- **Better experiment management**: A proper ML experiment tracker (Weights & Biases, MLflow) would complement the markdown logs
- **Parallel experimentation**: Running multiple experiments simultaneously on different GPUs
- **Automated submission**: Direct Kaggle API integration for submission and score tracking
