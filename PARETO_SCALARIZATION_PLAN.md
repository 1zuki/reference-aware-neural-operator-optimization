# Superseded reference-Pareto scalarization plan

The Pareto branch was tested and stopped. The active project status is now in
[`REFERENCE_GRADIENT_PLAN.md`](REFERENCE_GRADIENT_PLAN.md) and the baseline/null results remain in
[`PARETO_PILOT_REPORT.md`](PARETO_PILOT_REPORT.md).

## Decision

The disagreement-conditioned branch failed its full train/validation R0 gate.
The new active method is a bounded Pareto scalarization over the three
reference losses. It does not use disagreement as a control signal.

The null is conditioned FNO plus equal-reference AdamW. The candidate uses

```text
J_alpha = alpha * mean_r L_r
          + (1 - alpha) * tau * logsumexp(L_r / tau)
```

where `alpha` controls the mean-versus-worst-reference preference and `tau`
smooths the maximum. `alpha=1` is the equal scalarization limit. The first
implementation keeps one model, one AdamW optimizer, one forward/backward pass
over the matched references, and no test access.

## Scope

The first pilot compares:

1. equal scalarization (`alpha=1.0`);
2. mean/worst scalarization (`alpha=0.75`);
3. stronger worst-reference preference (`alpha=0.5`).

The preference set is selected on validation only. Every run keeps the same
architecture, seed, data order, update budget, checkpoint rule, and horizon
loss. Report the complete per-reference vector, mean, worst reference, runtime,
memory, and parameter/optimizer-state costs.

## Gates

- **P0:** verify the scalarization implementation against hand-computed losses.
- **P1:** run the short train/validation pilot on synthetic data, then on the
  parent train/validation roots if the contract passes.
- **P2:** compare preferences across seeds `18`, `36`, and `67` with matched
  budgets. Do not tune from the reserved test split.
- **P3:** open the reserved fresh-test pool once only after the preference,
  metric, checkpoint rule, and analysis are frozen.

The method branch stops if every Pareto preference is dominated by equal
scalarization, if the gain appears only on one reference, or if the resource
cost is material without a worst-reference benefit. A null scalarization result
is still a valid optimizer comparison.

The first three-seed short pilot met the stop condition: equal scalarization
was better on mean and worst-reference relative `L2` than both tested Pareto
preferences. The implementation remains useful as a transparent comparator,
but no longer justifies a longer preference sweep without a new hypothesis.

## Implementation

The active loss is `pareto_scalarized` in `src/training/losses.py`. Use
`configs/experiment/pareto_scalarized_smoke.yaml` for the smoke run and the
existing `scripts/train.py` entrypoint. The old DCRP plan in `PLAN.md` remains
as historical evidence and is superseded by this document.

The synthetic smoke run completed three epochs with `alpha=0.5` and
`tau=0.05`; the final validation loss was `0.05389`, mean reference relative
`L2` was `0.75479`, and worst-reference relative `L2` was `0.86194`. All
per-reference metrics were finite. This validates the code path only. It is
not parent-data evidence and does not select a preference.
