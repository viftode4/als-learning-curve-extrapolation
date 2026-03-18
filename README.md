# Alternative Learning Strategies — TU Delft DSAIT4025

Course materials, assignments, and Kaggle competition work for the Alternative Learning Strategies course (2026).

## Repository Structure

```
├── assignment 1/          AutoML & Metalearning (PFN notebook)
├── assignment 2/          Causal Inference (LaTeX report)
├── assignment 3/          Learning Curve Extrapolation (Kaggle competition)
│   ├── README.md          Project overview & results
│   ├── AI_WORKFLOW.md     How AI tools were used for experimentation
│   ├── EXPERIMENTS.md     Full experiment log (58+ experiments)
│   ├── src/               Core Python library
│   ├── experiments/       All experiment scripts
│   └── presentation/      Animated Remotion presentation
└── lectures/              Lecture notes & slides (weeks 1-8)
```

## Assignment 3: Learning Curve Extrapolation

The main project — a Kaggle competition to predict ML model error rates from partial learning curves.

**Best score**: 3.742 NLL using a 10-seed mu-weighted ResNet CNN ensemble.

**58 experiments** were run across ~30 hours using an AI-assisted workflow (Claude Code) on a laptop GPU and Kaggle T4 notebooks. No HPC cluster was needed.

- **[Project README](assignment%203/README.md)** — Problem description, solution architecture, score progression, key findings
- **[AI Workflow](assignment%203/AI_WORKFLOW.md)** — Detailed explanation of the human-AI collaboration loop
- **[Experiment Log](assignment%203/EXPERIMENTS.md)** — Every experiment with scores and takeaways
- **[Research Notes](assignment%203/RESEARCH.md)** — Literature review, technique analysis, residual analysis

## Lectures

Topic notes covering AutoML, metalearning, PFNs, Bayesian inference, learning curves, scaling laws, and causal inference. See [lectures/INDEX.md](lectures/INDEX.md).
