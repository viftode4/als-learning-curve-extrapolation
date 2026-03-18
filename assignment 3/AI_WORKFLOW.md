# AI-Assisted Experimental Workflow

This document describes the use of LLM-based coding agents (specifically Claude Code, Anthropic's CLI agent) as a collaborative tool for conducting ML experiments. The approach enabled 58+ experiments in approximately 30 hours on consumer hardware without access to HPC resources.

## Motivation

Machine learning research involves a repetitive loop: formulate a hypothesis, implement it, train, evaluate, and interpret results. The implementation and bookkeeping steps are often the bottleneck — not because they are intellectually difficult, but because they are time-consuming. An LLM coding agent can absorb much of this labor, allowing the researcher to focus on strategy, interpretation, and domain reasoning.

## Method

### Compute environment

All experiments were conducted on:
- A laptop with a 6 GB NVIDIA GPU (local validation, 8–15 min per model)
- Kaggle T4 GPU notebooks (final training and submission, ~3 min per model)

No HPC cluster, cloud GPU instances, or distributed training were used.

### Division of labor

The workflow was structured as an iterative human-AI loop:

```
  Researcher                              Agent
  ──────────                              ─────
  Formulates hypothesis              Implements experiment script
  (e.g., "weight samples             (architecture, training loop,
   by error rate")                     evaluation pipeline)
        │                                    │
        │                                    ▼
        │                              Trains on GPU
        │                              (8–15 min local, 3 min Kaggle)
        │                                    │
        ▼                                    ▼
  Reviews results,                    Computes metrics, compares
  decides next direction              to baselines, logs results
        │                                    │
        └──────── loop repeats ──────────────┘
```

**Researcher responsibilities**: Strategic direction (which approaches to pursue or abandon), domain interpretation (understanding why a technique helped or failed), quality control (reviewing generated code), and resource allocation (deciding when to use limited Kaggle submissions).

**Agent responsibilities**: Code generation from high-level descriptions, literature search and paper retrieval, metric computation and result comparison, experiment log maintenance, debugging and compatibility fixes, and documentation.

### Session structure

The project spanned four sessions over approximately two weeks:

| Session | Duration | Experiments | NLL progression | Focus |
|---------|----------|-------------|-----------------|-------|
| 1 (Feb 27) | ~8 h | 5 | 4.409 → 3.837 | Parametric baselines, first CNN, delta prediction |
| 2 (Feb 28–Mar 2) | ~26 h | 40+ | 3.837 → 3.793 | Transformers, foundation models, calibration ablations, ensemble scaling |
| 3 (Mar 3–5) | ~6 h | 8 | 3.793 → 3.786 | Mu-weighting discovery, technique combination testing |
| 4 (Mar 6–9) | ~4 h | 5 | 3.786 → 3.742 | Final technique combination and submission |

## Impact on experiment velocity

The agent reduced the time for each iteration of the experiment loop:

| Task | Estimated manual time | With agent |
|------|----------------------|------------|
| Implement experiment script | 30–60 min | 2–5 min |
| Compute and compare metrics | 15–30 min | 1–2 min |
| Search literature for relevant techniques | 1–2 h | 5–10 min |
| Update experiment log | 10–15 min | Handled automatically |
| Debug training or compatibility issues | 30–60 min | 5–15 min |

The approximate 10× reduction in implementation overhead shifted the bottleneck from coding to GPU training time (~8–15 min per model) and strategic decision-making. This is what made conducting 58+ experiments feasible within ~30 hours of total work.

## Worked example: mu-weighting discovery (EXP-047)

To illustrate the workflow concretely:

1. **Researcher observation**: Residual analysis from EXP-036 showed that prediction error variance increases with the learner's error rate (σ = 0.027 for μ < 0.20 vs. σ = 0.072 for μ ∈ [0.60, 0.80)).

2. **Researcher hypothesis**: "Sample weighting by error rate during training may improve predictions for hard learners."

3. **Agent implementation**: Generated `exp047_sample_weight.py` (~150 lines). Designed the weighting scheme (`w = 2.0` for μ > 0.2, `w = 3.0` for μ > 0.4), modified the training loop to apply per-sample weights to Huber loss, trained the model, and evaluated on the calibration set.

4. **Result**: −0.097 NLL improvement — the single largest per-technique gain observed in the entire project.

5. **Follow-up**: The researcher asked whether mu-weighting composes with ensembling. The agent wrote `kaggle_exp050_muweight_ensemble.py` combining both techniques with sigma calibration. Validated on Kaggle (EXP-050: 3.886 single model; EXP-055: 3.742 with 10-seed ensemble).

## Systematic experiment tracking

A critical component of the workflow was maintaining structured experiment logs. Each experiment was recorded with:
- Experiment ID, method description, and hyperparameters
- Local calibration/test NLL and Kaggle NLL (when submitted)
- Delta versus baseline (EXP-016)
- Status classification: improved / neutral / degraded / catastrophic

This log served three purposes:
1. **Prevented redundant exploration**: Rejected approaches (e.g., per-learner sigma, which failed in EXP-005, EXP-032A, and EXP-032B) were explicitly marked, avoiding re-investigation.
2. **Identified patterns**: The observation that all calibration-focused experiments yielded neutral or negative results led to the finding that point prediction quality, not calibration, is the bottleneck.
3. **Documented negative results**: 35+ of the 58 experiments produced no improvement. These are as valuable as positive results for understanding the problem structure.

## Limitations

**Where the agent was effective**: Boilerplate code generation, systematic metric computation, literature retrieval, documentation, and debugging.

**Where the agent was not effective**: Deciding when to abandon a line of inquiry (the researcher had to recognize diminishing returns), creative hypotheses (the mu-weighting insight originated from the researcher's analysis of residuals, not from the agent), understanding hardware constraints (VRAM limits, realistic training time estimates), and competition-specific strategy (managing the 5/day Kaggle submission limit).

## Potential extensions

Several improvements to this workflow are straightforward:

- **Autonomous hyperparameter sweeps**: For low-risk variations (learning rate, batch size, number of seeds), the agent could propose and execute experiments without explicit approval.
- **Integration with experiment trackers**: Tools such as Weights & Biases or MLflow would complement the markdown-based logs with automatic metric logging, artifact versioning, and visualization.
- **Parallel experimentation**: Running independent experiments simultaneously across multiple GPUs or cloud instances.
- **Direct competition API integration**: Automating Kaggle submission and score retrieval to close the evaluation loop entirely.
