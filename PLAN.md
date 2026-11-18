# Final project plan: reference-aware evaluation

## Decision

The project will not claim a new optimizer. The optimizer-invention branch is
closed after the disagreement signal, scalarization, spectral, gradient,
loss-only, proposal-gating, and trust-region checks produced null, mixed, or
negative evidence. The remaining work is a controlled evaluation study with a
paper-shaped result and a reproducible course submission.

The contribution is a protocol for evaluating neural operators when the training
target is a numerical reference rather than a unique physical label. The study
makes reference choice visible, measures the per-reference trade-off, compares
solver conditioning with anonymous compromise prediction, and audits
reference-aware update rules under matched compute. The negative and mixed
optimizer results are part of the contribution.

## Proposed title and pitch

**When the Solver Is the Label: Reference-Aware Evaluation of Neural Operators
for Tsunami Surrogates**

> Neural surrogates for tsunami flow are often trained against one numerical
> solver as if it were ground truth. We build a matched three-reference
> benchmark and test whether solver conditioning and reference-aware update
> rules improve the mean-versus-worst-reference trade-off. Across controlled
> train/validation experiments, conditioning gives a clear evaluation frame,
> while optimizer gains remain mixed or negative. A MUSCL-HR/Boussinesq pair
> sensitivity study shows that removing one reference changes the objective but
> does not rescue the optimizer. The result is an evidence-gated benchmark and
> an honest assessment of when numerical-reference disagreement is actionable.

This is a plausible conference-style application/evaluation or workshop paper.
It must be presented as a reference-aware benchmark and optimizer audit, not as
a universal optimization method. Acceptance is not guaranteed; the paper earns
its value through controlled comparisons, complete reporting, and reproducible
artifacts.

## Research questions

### Q1 — What is the target being learned?

When identical tsunami scenarios are solved by Hydrostatic, MUSCL-HR, and the
study-defined Boussinesq reference, how large is the solver-to-solver spread,
and how does it affect the error vector of a neural operator?

### Q2 — Does solver conditioning change the evaluation problem?

Does a model that receives the requested reference identity reduce anonymous
compromise behavior while preserving a matched compute and data protocol?

### Q3 — Can an optimizer improve the declared objective?

Do reference-aware update rules improve mean and worst-reference validation error
over equal-reference AdamW under fixed seeds, updates, architecture, and lineage?

### Q4 — Is any optimizer result robust to reference selection?

Does the conclusion survive a secondary MUSCL-HR/Boussinesq pair objective while
Hydrostatic remains in the primary benchmark?

## Hypotheses and claim boundaries

These are analysis hypotheses, not promises:

1. Matched solver targets differ enough that one anonymous output can be closer to
   different references for different scenarios.
2. Solver conditioning can report per-reference errors directly instead of hiding
   them in one compromise output.
3. Reference-aware updates are not automatically useful. A candidate must beat
   equal AdamW on mean and worst-reference validation error under matched compute.
4. Removing Hydrostatic can change objective geometry, but it cannot rewrite the
   primary three-reference conclusion.

The paper may claim only what the completed experiments support. It must not claim
physical truth, solver superiority, a universal optimizer, the first
reference-aware optimizer, or a significant improvement when the paired interval
includes zero.

## Frozen scientific scope

### Primary benchmark

- References: Hydrostatic, MUSCL-HR, and Boussinesq.
- Matched scenarios and common-time targets from the parent benchmark contract.
- Solver-conditioned FNO with equal-reference AdamW and parent-compatible row
  sampling as the primary null.
- Seeds `18`, `36`, and `67`.
- Train and validation for checkpoint selection and method comparison.
- Existing parent test results are prior-test evidence for this repository.
- The reserved fresh-test pool remains closed until analysis and claims are frozen.

### Secondary sensitivity benchmark

- References: MUSCL-HR and Boussinesq only.
- Hydrostatic remains in the primary benchmark and is not deleted.
- Equal 50/50 row allocation, 21 rows per reference in a 42-row batch.
- The four-epoch, three-seed baseline pilot is complete.
- Pair target-gap RMSE is `0.003034` on train and `0.002989` on validation.
- Boussinesq is the worst retained reference on all three pilot seeds.
- This is sensitivity evidence, not a new optimizer result.

### Closed branches

Do not start new runs for these without a new written hypothesis and gate:

- disagreement-conditioned allocation after failed R0;
- Pareto scalarization preference sweeps;
- spectral weighting;
- raw-gradient conflict removal;
- generic post-Adam metric correction;
- loss-only robust weighting or loss-ratio proposal gating;
- the reference-conditional trust-region rule, whose synthetic quadratic gate
  improved the worst objective on only 2/5 seeds and regressed on 3/5.

Existing proposal-blend and post-Adam alignment runs remain comparators. They are
not promoted to methods.

## Final comparison matrix

Use completed artifacts first. Do not retrain a condition only to make the table
look symmetrical unless a missing artifact prevents a required comparison.

| Family | Condition | Role | Primary report |
|---|---|---|---|
| Model contract | Anonymous AdamW | compromise-output control | per-reference, mean/worst error and nearest-reference geometry |
| Model contract | Solver-conditioned AdamW | primary null | full error vector and mean/worst error |
| Model contract | Independent/shared-trunk controls | Gate-A context | sharing and per-reference trade-off |
| Update rule | Equal AdamW | baseline for every comparison | matched update and resource accounting |
| Update rule | Post-Adam alignment | applied-update control | diagnostic comparator only |
| Update rule | Adam-space proposal blend | strongest exploratory comparator | seed deltas and paired uncertainty |
| Update rule | Exact finite-step proposal | expensive diagnostic | quality versus forward-pass cost |
| Robust loss | Worst-reference loss | loss-only control | negative/mixed result if included |
| Sensitivity | MUSCL-HR/Boussinesq AdamW | secondary objective check | pair mean/worst and target-gap geometry |

The trust-region rule is reported as a failed mechanism gate, not run as a parent
optimizer condition.

## Evaluation contract

For every retained condition, report:

- per-reference denormalized RMSE, MAE, and relative $L_2$;
- the complete error vector, mean-reference error, and worst-reference error;
- horizon-wise error curves and late-horizon behavior;
- target solver gaps and disagreement-stratified error where supported;
- seed-level deltas against matched AdamW;
- grouped scenario bootstrap intervals and across-seed summaries;
- optimizer steps, forward/backward passes, wall time, peak memory, and checkpoint
  rule;
- data, configuration, checkpoint, and parent-commit lineage.

Nearest-reference frequency is reported only for anonymous compromise outputs. It
is not meaningful for an explicitly reference-conditioned output.

## Analysis panels

1. **Benchmark geometry:** matched-reference setup, solver-gap distributions, and
   anonymous nearest-reference pattern. Explain that roughly 55/33/12 is
   compromise-output geometry, not row imbalance.
2. **Model contract:** anonymous, conditioned, and sharing controls with the full
   per-reference error vector.
3. **Optimizer audit:** seed-level mean/worst deltas, uncertainty intervals, and
   quality versus compute for proposal, alignment, robust-loss, and finite-step
   comparators. Put null and negative results beside the best exploratory result.
4. **Sensitivity and failure boundary:** pair baseline, Boussinesq difficulty,
   and the failed synthetic trust-region gate.

Main tables must contain exact denominators, seeds, update budgets, and interval
definitions. Supplementary material should contain config hashes, checkpoint
hashes, full histories, and the fresh-test reservation record.

## Paper structure

1. **Introduction:** numerical solver choice is part of the target contract.
2. **Related work:** neural operators, multi-fidelity/multi-reference supervision,
   multi-objective/DRO optimization, and evaluation under discretization uncertainty.
3. **Benchmark and protocol:** matched scenarios, references, common time grid,
   inputs, splits, seeds, and resource matching.
4. **Diagnostics and update rules:** define the error vector and each comparator
   without presenting it as a universal optimizer.
5. **Results:** model contract, optimizer audit, pair sensitivity, uncertainty,
   and resource cost.
6. **Limitations:** one tsunami benchmark, numerical references are not physical
   truth, finite seed count, no broad PDE generalization, and no positive optimizer
   claim.
7. **Conclusion:** reference-aware evaluation is actionable; optimizer gains are
   conditional and currently unsupported beyond exploratory comparisons.

## Exact execution roadmap

### Phase 1 — Freeze the evidence set

1. Do not launch new optimizer training.
2. Verify every selected result has terminal status, history, checkpoint, seed, and
   matching config.
3. Build one aggregate machine-readable table with one row per seed and condition.
4. Label prior-test evidence separately from train/validation-only evidence.

### Phase 2 — Build the paper analysis bundle

1. Recompute summary tables from saved artifacts, never by hand-copying numbers.
2. Generate the four analysis panels above.
3. Add paired scenario bootstrap intervals and across-seed summaries.
4. Check names, units, target scales, seeds, and update counts.
5. Keep the fresh-test reservation and manifest unchanged.

### Phase 3 — Course submission

Deliver a four-to-six-page conference-style report, the four evidence figures, a
reproducibility appendix with exact commands and artifact paths, and a short oral
explanation of why the null result is informative.

The course claim is:

> We tested whether reference-aware optimization helps under a controlled
> multi-reference tsunami benchmark and found mixed/null evidence, while the
> evaluation protocol and failure analysis remained reproducible.

### Phase 4 — Final-test gate

Open the reserved fresh-test pool only after tables, primary metric, checkpoint
choices, and interpretation text are frozen. Evaluate the primary conditioned
AdamW baseline and one predeclared strongest comparator once. Do not tune on that
result, add methods, or reopen the failed trust-region branch. If the course
deadline does not require it, leave the pool closed and state that the work uses
train/validation plus prior-test evidence.

### Phase 5 — Submission package

Before supervisor or venue submission, verify that every numeric claim maps to a
local artifact and output field, every citation is verified, all public-facing
descriptions agree, and no private data, credentials, fresh-test artifacts, or
stale checkpoints enter the archive.

## Stop conditions

Stop adding methods when the aggregate table is complete and remaining work is
only another hyperparameter or optimizer sweep. Stop the paper claim at
“controlled evaluation and mixed/null optimizer evidence” if intervals include
zero, seed directions disagree, or a comparator costs materially more without a
clear gain. A null result is publishable only when controls, uncertainty, and the
failure boundary are clear.

## Immediate next action

Create the aggregate analysis table and the four paper figures from existing
artifacts. Then draft the abstract, methods, and results around the evidence
before deciding whether the one-time fresh-test gate is necessary.
