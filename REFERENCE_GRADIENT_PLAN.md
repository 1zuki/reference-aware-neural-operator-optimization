# Historical gated reference-gradient balancing plan

This document records the gated reference-gradient comparator after the
disagreement R0, Pareto, and spectral branches failed to improve the
conditioned AdamW baseline. The supported project path is documented in
`PROJECT_DECISION_AND_ROADMAP.md`.

## Research question

Does a bounded, gated reference-gradient update improve the solver-conditioned
surrogate while preserving the target-specific gains established in the parent
paper?

The parent paper shows that supplying solver identity lowers error for all three
references, with the largest relative gain for the Boussinesq target. A live
gradient probe on the corresponding conditioned checkpoints found a repeatable
reference-level norm imbalance, with maximum-to-minimum norm ratios of `1.73`,
`1.94`, and `1.90` for seeds `18`, `36`, and `67`. Pairwise directions were
mostly positive but one seed had near-zero alignment. This supports testing
dynamic gradient balancing, not another static scalarized objective.

## Candidate update

The null remains equal-reference horizon-weighted MSE with AdamW:

```text
L_0 = mean_r L_r
```

For each matched batch, compute per-reference gradients `g_r` and norms `n_r`.
The candidate uses bounded inverse-norm weights with exponential smoothing:

```text
u_r = clip((mean(n) / (n_r + eps))^gamma, min_weight, max_weight)
```

The weights are normalized to have mean one. The candidate update is applied
only when either the norm ratio exceeds `norm_ratio_threshold` or the
normalized gradient alignment falls below `alignment_threshold`; otherwise the
update is exactly the equal-reference mean gradient. AdamW remains the base
optimizer and receives the combined gradient.

The implementation is intentionally bounded and stateful. It reports per-step
gradient norms, alignment, gate rate, and reference weights. The balancer state
is stored in checkpoints so resume behavior remains reproducible.

## Viability gates

1. **Unit gate:** synthetic gradients verify equal-update fallback, bounded
   inverse-norm weighting, complex Fourier gradients, and state restoration.
2. **Smoke gate:** conditioned synthetic training completes with finite losses,
   checkpoints, and gradient diagnostics.
3. **Parent pilot:** compare equal AdamW and gated balancing on train/validation
   data only, using seeds `18`, `36`, and `67`, equal four-epoch/ten-batch
   budgets, and `val_worst_reference_rel_l2` for checkpoint selection.
4. **Confirmation:** run the full matched parent budget only if at least two of
   three seeds improve worst-reference error without a meaningful regression in
   overall or mean-reference error and without unacceptable resource cost.
5. **Fresh test:** remain closed until the candidate, metric, and analysis are
   frozen. Do not tune from the reserved pool.

The earlier short matched-scenario parent pilot passed, but that protocol was
not parent-compatible. The corrected parent-row screen is recorded in
`REFERENCE_GRADIENT_PARENT_ROW_REPORT.md`. The candidate improved only seed 18
and regressed seeds 36 and 67, while costing 1.45x to 1.69x the null. The full
confirmation gate therefore fails and the branch is closed for method claims.

The candidate is a viability experiment, not a publication claim. A null result
closes this branch and leaves the conditioned AdamW model as the supported
baseline.

## Loss-aware follow-up

The full-budget comparison improved mean-reference error for seeds 18 and 36
but increased worst-reference error. The follow-up keeps the bounded inverse
gradient weighting and multiplies it by a bounded training-loss ratio:

```text
w_r = clip((mean(n) / (n_r + eps))^gamma, min_weight, max_weight)
      * clip((L_r / mean(L))^alpha, loss_min_weight, loss_max_weight)
```

The pilot used `alpha = 0.5`, loss-weight bounds `[0.75, 1.5]`, and the same
train/validation protocol. Its matched-scenario result was small and
seed-sensitive, and the corrected parent-row candidate did not pass the
improvement gate. Do not promote this follow-up without a new hypothesis and a
new predeclared experiment.
