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
is frozen. See [`PLAN.md`](PLAN.md) for the paper and course roadmap.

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

The disagreement R0 gate, Pareto scalarization, spectral weighting, and gated
reference-gradient balancing all failed their corrected improvement gates. They
remain historical comparators. The parent-compatible row baseline and its
validation evidence are recorded in
[`PARENT_ROW_PARITY_REPORT.md`](PARENT_ROW_PARITY_REPORT.md); the gradient
candidate result is in
[`REFERENCE_GRADIENT_PARENT_ROW_REPORT.md`](REFERENCE_GRADIENT_PARENT_ROW_REPORT.md).
The follow-up AdamW update-geometry audit is recorded in
[`UPDATE_GEOMETRY_AUDIT.md`](UPDATE_GEOMETRY_AUDIT.md). It shows that raw
reference conflicts are substantially reshaped by the saved AdamW state, so a
future candidate must be evaluated at the applied-update level.
The exploratory post-Adam screen is recorded in
[`REFERENCE_UPDATE_ALIGNMENT_PILOT_REPORT.md`](REFERENCE_UPDATE_ALIGNMENT_PILOT_REPORT.md).
The full confirmation kept the candidate's mean-reference gains but did not
establish a reliable worst-reference improvement under the three-seed paired
interval. The fresh test remains closed.
The Adam-space proposal-blend comparator is documented in
[`REFERENCE_PROPOSAL_BLEND_REPORT.md`](REFERENCE_PROPOSAL_BLEND_REPORT.md). It
is the strongest current branch, with two of three full-confirmation seeds
improving and one seed regressing.
Two independent replication seeds also improved under the full parent-row
budget, but those seeds were selected after the original result, so the pooled
evidence remains exploratory.
The next fixed-seed protocol is recorded in
[`PREREGISTERED_PROPOSAL_BLEND_REPLICATION.md`](PREREGISTERED_PROPOSAL_BLEND_REPLICATION.md).
Its three seeds all improved under full training. The paired interval still
crosses zero, so the result remains exploratory.
The validation horizon decomposition is recorded in
[`REFERENCE_PROPOSAL_BLEND_HORIZON_REPORT.md`](REFERENCE_PROPOSAL_BLEND_HORIZON_REPORT.md).
The fresh-test reservation preflight and larger-target generation sequence are
recorded in [`FINAL_TEST_PREFLIGHT.md`](FINAL_TEST_PREFLIGHT.md).
The optimizer branch closure is recorded in
[`OPTIMIZER_RESEARCH_EXIT_REPORT.md`](OPTIMIZER_RESEARCH_EXIT_REPORT.md).
The secondary MUSCL-HR/Boussinesq sensitivity plan is recorded in
[`REFERENCE_PAIR_ABLATION_PLAN.md`](REFERENCE_PAIR_ABLATION_PLAN.md).

The corrected exact finite-step proposal gate is retained as an opt-in
comparator. It evaluates the baseline and bounded Adam-space candidates at
the finite parameter update, then uses the same normalized worst-reference
change scale as the first-order gate. In the three-seed screen it improved on
equal AdamW for all seeds but beat the first-order blend on only one seed while
using five times the forward-pass accounting. See
[`FINITE_STEP_PROPOSAL_CORRECTED_SCREEN.md`](FINITE_STEP_PROPOSAL_CORRECTED_SCREEN.md).

The canonical execution record is in [`PROJECT_DECISION_AND_ROADMAP.md`](PROJECT_DECISION_AND_ROADMAP.md).
The concise claim boundary and handoff status are in [`PROJECT_STATUS.md`](PROJECT_STATUS.md).
Exact reproduction commands are in [`REPRODUCE.md`](REPRODUCE.md).
The literature-based claim boundary is in [`NOVELTY_BOUNDARY.md`](NOVELTY_BOUNDARY.md).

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
