# Disagreement-Conditioned Pareto Optimization for Tsunami Neural Operators

Research planning and implementation repository for DCRP, a disagreement-conditioned Pareto allocation study in solver-conditioned tsunami neural operators trained on matched numerical references.

## Locked direction

We build around this question:

> Can matched numerical-reference disagreement condition a robust/Pareto allocation policy that improves the mean-versus-worst-reference trade-off of a shared tsunami neural operator?

The conditional optimization question is whether this signal improves a declared mean-versus-worst-reference objective under a fixed budget. The project uses ordinary AdamW as the training optimizer. The candidate contribution is the allocation policy: how scenario attention and reference loss weights respond to matched solver disagreement.

The central mechanistic hypothesis is:

```text
matched target disagreement
        -> reference/scenario risk allocation
        -> mean-versus-worst-reference Pareto trade-off
```

Every arrow is an empirical question. Negative cosine similarity is a gradient diagnostic; it is not, by itself, evidence of negative transfer.

## Project identity

- **Working paper title:** Disagreement-Conditioned Pareto Optimization for Solver-Conditioned Tsunami Neural Operators
- **Internal method family:** `DCRP` (Disagreement-Conditioned Robust/Pareto allocation)
- **Candidate method:** a bounded scenario-sampling and reference-weighting policy, only if the signal and pilot gates justify it.

## Why this benchmark

The parent project, [`tsunami-surrogate`](tsunami-surrogate/README.md), provides a useful scientific-ML setting:

- identical scenarios evaluated by Hydrostatic, MUSCL-HR, and Boussinesq numerical references;
- matched trajectories sampled at common requested times;
- a solver-conditioned surrogate mapping `f_theta(x, r) -> y_r`;
- reference-specific, cross-reference, horizon, and robustness diagnostics;
- a conventional AdamW training procedure that can serve as a controlled baseline.

The parent manuscript studies how numerical-reference choice changes surrogate evaluation. This project studies whether the same matched-reference structure can guide a robust/Pareto training allocation. The parent work is prior context; its private data, checkpoints, and credentials are not copied here.

## What we will do

1. Freeze the parent benchmark contract: data lineage, splits, normalization, architecture, horizon loss, checkpoint rules, and baseline optimizer.
2. Measure matched target disagreement and held-out baseline error under ordinary AdamW.
3. Retain the shared-trunk/reference-head and independent models as Gate-A context controls, with compute and capacity accounting.
4. Run a train/validation-only signal check for matched disagreement versus ordinary scenario difficulty.
5. Use a stratified shuffled-disagreement control that preserves solver-pair and horizon distributions while destroying scenario correspondence.
6. If the signal survives, compare disagreement-only allocation, bounded robust weighting, difficulty-only allocation, and the combined DCRP policy under ordinary AdamW.
7. Use fresh final-test data, multiple seeds, paired intervals, and resource accounting before making a method or publication claim.

## Scope

### DS106 core

- one parent tsunami benchmark;
- one fixed solver-conditioned neural-operator architecture;
- Gate A context plus R0–R2 evidence gates;
- a small, fair DCRP baseline set;
- at least three seeds for the core comparison when compute allows;
- validation-only method selection and a fresh or explicitly separated final test.

### Deferred extensions

- learned bilevel routing or loss schedules;
- geometry-preservation loss as a central objective;
- temporal or spatially localized optimizer routing;
- disagreement-aware curriculum learning;
- multiple neural-operator backbones;
- Burgers, Darcy, Navier-Stokes, or another PDE benchmark;
- broad optimizer sweeps;
- theory of optimal disagreement-to-slack calibration.

These are continuation options, not promises of multiple papers.

## Current status

The full R0 signal gate is complete on all 10,000 train and 1,000 validation
scenarios and fails: disagreement does not add supported predictive value beyond
the controls. The conditioned AdamW model remains the baseline study, the R1
DCRP pilot is stopped, and the reserved final-test pool remains closed. See
[`R0_SIGNAL_REVIEW.md`](R0_SIGNAL_REVIEW.md) for the measured result.

The detailed plan is in [`PLAN.md`](PLAN.md). The canonical execution record is in [`PROJECT_DECISION_AND_ROADMAP.md`](PROJECT_DECISION_AND_ROADMAP.md).

Run the R0 gate after producing fixed-baseline predictions for both allowed
splits:

```bash
python scripts/run_r0_signal.py \
  --train-bundle /path/to/train-r0.npz \
  --val-bundle /path/to/val-r0.npz \
  --output /path/to/r0-report.json
```

## Implementation scaffold

The code follows the parent project layout:

- `src/data`: matched-reference `.npz` loading, validation, and a synthetic smoke dataset;
- `src/models`: a solver-conditioned FNO, shared-trunk/reference-head control, and independent reference control;
- `src/training`: equal-reference AdamW training and validation metrics;
- `src/evaluation`: target disagreement and the train/validation-only R0 signal gate;
- `configs/` and `scripts/`: YAML-driven entrypoints matching the sibling project style.

The portable dataset contract is:

```text
inputs          [N, C, H, W]
targets         [N, R, O, H, W]
reference_names [R]
scenario_id     [N]
```

`targets[:, r]` remains matched to the same scenario across references. The baseline logger records disagreement, validation metrics, optimizer-state and peak-memory accounting, wall time, parameter count, hardware, configuration, and checkpoint metadata. R0 consumes strict train/validation bundles with `inputs`, `targets`, fixed-baseline `predictions`, `reference_names`, `scenario_id`, and metadata declaring `split: train` or `split: val`.
