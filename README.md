# Alternative Learning Strategies

**Course**: DSAIT4025, TU Delft, 2026
**Author**: Vlad Iftode (Group 3)

This repository contains coursework and research for the Alternative Learning Strategies course, covering topics in AutoML, metalearning, Bayesian inference, learning curve extrapolation, and causal inference.

## Contents

| Directory | Description |
|-----------|-------------|
| [`assignment 3/`](assignment%203/) | **Learning curve extrapolation** — Kaggle competition on probabilistic prediction of ML model performance from partial learning curves. Achieved 3.742 median NLL through systematic experimentation with neural ensembles. |
| `assignment 2/` | Causal inference exercises and report |
| `assignment 1/` | AutoML and metalearning (Prior-Fitted Networks) |
| `lectures/` | Lecture notes and topic summaries (weeks 1–8) |

## Assignment 3: Learning Curve Extrapolation

The primary contribution of this repository. Given partial learning curves from the LCDB-11 dataset, the task is to predict the error rate 16 anchor points ahead, expressed as a probability mass function over 1,000 bins and evaluated by median negative log-likelihood.

The final model is a 10-seed mu-weighted ResNet CNN ensemble with calibrated truncated Gaussian output. Development followed an AI-assisted experimental workflow, enabling 58+ experiments across approximately 30 hours of compute on consumer hardware (laptop GPU and Kaggle T4 notebooks).

**Documentation**:

- [Problem formulation, method, and results](assignment%203/README.md)
- [AI-assisted experimental workflow](assignment%203/AI_WORKFLOW.md)
- [Complete experiment log](assignment%203/EXPERIMENTS.md)
- [Research notes and literature review](assignment%203/RESEARCH.md)

## Lecture Notes

Summaries and notes from course lectures covering AutoML, metalearning, Prior-Fitted Networks, Bayesian inference, learning curves, scaling laws, and causal inference. See the [lecture index](lectures/INDEX.md).
