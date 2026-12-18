# Parent-Compatible Reference-Aware Optimization for Tsunami Neural Operators

Research code for evidence-gated evaluation of solver-conditioned tsunami neural
operators under multiple numerical references.

## Locked direction

The supported result is a reproducible parent-compatible evaluation baseline:

```text
pooled solver rows -> 21 rows per reference per batch -> equal AdamW
```

The research question is:

> What changes when the numerical solver is part of the target label, and do
> reference-aware update rules improve the mean-versus-worst-reference trade-off
> under a matched benchmark protocol?

The null is ordinary AdamW with equal-reference horizon-weighted MSE. Existing
reference-aware update rules are retained as transparent comparators, not as a
confirmed optimizer contribution:

```text
u_r = clip((mean(n) / (n_r + eps))^gamma, min_weight, max_weight)
g   = mean_r(weight_r * g_r)
```

The optimizer-invention branch is closed after mixed, null, and negative
results. The reserved fresh-test split remains closed until the final analysis
is frozen. See [`docs/PLAN.md`](docs/PLAN.md) for the paper and course roadmap.

## Project identity

- **Working paper title:** Reference-Aware Evaluation and Optimizer Diagnostics for Solver-Conditioned Tsunami Neural Operators
- **Supported baseline:** equal-reference AdamW with balanced independent solver rows.
- **Historical comparator:** bounded inverse-gradient reference balancing with an AdamW base optimizer.

## Why this benchmark

The parent project, [`tsunami-surrogate`](tsunami-surrogate/README.md), provides a useful scientific-ML setting:

- identical scenarios evaluated by Hydrostatic, MUSCL-HR, and Boussinesq numerical references;
- matched trajectories sampled at common requested times;
- a solver-conditioned surrogate mapping `f_theta(x, r) -> y_r`;
- reference-specific, cross-reference, horizon, and robustness diagnostics;
- a conventional AdamW training procedure that can serve as a controlled baseline.

The parent manuscript studies how numerical-reference choice changes surrogate evaluation and shows that solver identity improves agreement with each requested target. This project tests whether the same matched-reference structure can guide the training update. The parent work is prior context; its private data, checkpoints, and credentials are not copied here.

## What we will do

1. Freeze the parent benchmark contract: data lineage, splits, normalization, architecture, horizon loss, checkpoint rules, and baseline optimizer.
2. Retain the shared-trunk/reference-head and independent models as Gate-A context controls, with compute and capacity accounting.
3. Measure reference-gradient norms and alignment on the conditioned baseline.
4. Compare candidate optimizers only under the parent-compatible row protocol.
5. Use train/validation evidence, multiple seeds, paired intervals, and resource accounting before making a method or publication claim.

## Scope

### DS106 core

- one parent tsunami benchmark;
- one fixed solver-conditioned neural-operator architecture;
- Gate A context plus the gradient-geometry and reference-gradient pilot gates;
- a small, fair optimizer comparison;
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

The disagreement R0 gate, Pareto scalarization, spectral weighting, gated
reference-gradient balancing, and finite-step branches remain historical
comparators after corrected null, mixed, or negative gates. Their detailed
narratives were moved to the local ignored `notes/archive/` directory; the
machine-readable evidence used by the paper remains in the root JSON files and
`results/paper_analysis/`. The optimizer-exit boundary is in
[`docs/OPTIMIZER_RESEARCH_EXIT_REPORT.md`](docs/OPTIMIZER_RESEARCH_EXIT_REPORT.md).

The four-epoch matched CAGrad-to-AdamW screen completed on seeds 18, 36, and
67. CAGrad was worse on the worst-reference validation metric for all three
seeds and used about 1.78 times the training wall time. A fresh 256-epoch
matched campaign is now configured under
[`configs/experiment/cagrad_parent_256.yaml`](configs/experiment/cagrad_parent_256.yaml);
its output root is ignored until the campaign is complete and audited. This
longer run is a convergence comparison, not a new optimizer claim.

The canonical execution record is in [`docs/PROJECT_DECISION_AND_ROADMAP.md`](docs/PROJECT_DECISION_AND_ROADMAP.md).
The concise claim boundary is in [`docs/PROJECT_STATUS.md`](docs/PROJECT_STATUS.md).
Exact reproduction commands are in [`docs/REPRODUCE.md`](docs/REPRODUCE.md).
The literature-based claim boundary is in [`docs/NOVELTY_BOUNDARY.md`](docs/NOVELTY_BOUNDARY.md).
The CAGrad protocol and recovery rules are in [`docs/CAGRAD_PILOT_PROTOCOL.md`](docs/CAGRAD_PILOT_PROTOCOL.md).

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
- `src/training`: AdamW training, reference-gradient balancing, validation metrics, and historical comparator losses;
- `src/evaluation`: target disagreement, R0 signal analysis, and historical spectral residual audits;
- `configs/` and `scripts/`: YAML-driven entrypoints matching the sibling project style.

Run the frequency audit on an R0 bundle with:

```bash
python scripts/audit_spectral_bundle.py \
  --bundle /path/to/train-r0.npz --split train \
  --output /path/to/spectral-report.json
```

The portable dataset contract is:

```text
inputs          [N, C, H, W]
targets         [N, R, O, H, W]
reference_names [R]
scenario_id     [N]
```

`targets[:, r]` remains matched to the same scenario across references. The baseline logger records disagreement, validation metrics, optimizer-state and peak-memory accounting, wall time, parameter count, hardware, configuration, and checkpoint metadata. R0 consumes strict train/validation bundles with `inputs`, `targets`, fixed-baseline `predictions`, `reference_names`, `scenario_id`, and metadata declaring `split: train` or `split: val`.
