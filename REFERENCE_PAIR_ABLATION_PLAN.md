# MUSCL-HR/Boussinesq pair-ablation plan

## Motivation

The updated parent paper reports a stable anonymous-model nearest-reference
pattern of roughly Hydrostatic `55%`, MUSCL-HR `33%`, and Boussinesq `12%`.
This is not a training-class imbalance: the parent-compatible optimizer uses
equal solver-row allocation. It is a compromise-output geometry effect.

The updated numerical diagnostics also show weaker tested Hydrostatic
resolution behavior than MUSCL-HR: Hydrostatic median observed orders are
`0.457` (relative $L_2$) and `0.357` (RMSE), while MUSCL-HR gives `1.456` and
`1.372`. The periodic linear-wave diagnostic reports Hydrostatic finest-grid
relative $L_2$ errors of `0.0334`--`0.0526` versus `0.007394`--`0.007396` for
MUSCL-HR. These results justify a sensitivity study, not deletion of the
Hydrostatic reference or a claim that it is invalid.

## Predeclared comparison

Keep the three-reference experiment as the primary benchmark. Add one
secondary pair experiment using only MUSCL-HR and Boussinesq:

1. Pair baseline: equal-reference AdamW with 50/50 row allocation.
2. Pair trust-region candidate: the reference-conditional update rule after
   it passes the synthetic quadratic sanity test.
3. Optional descriptive controls: the existing proposal blend and equal
   AdamW, with no new tuning from validation results.

Use the same conditioned architecture, normalization lineage, train/validation
scenarios, checkpoint metric, update budget, and seeds `18`, `36`, and `67`.
Report per-reference error, mean and worst-reference error, pairwise solver gap,
nearest-reference frequency, gate activation, wall time, and backward/forward
passes. Do not compare pair results to three-reference results as if they were
the same objective; compare each candidate to its own pair baseline.

The pair setup diagnostic and four-epoch baseline pilot are now complete. The
anonymous pooled rows were filtered to MUSCL-HR and Boussinesq, with solver IDs
remapped to `0` and `1`; the primary Hydrostatic benchmark was not changed. The
setup passed matched-roster, physical-input, and 21/21 batch-balance checks.
The pilot's mean pair worst-reference relative $L_2$ was `0.343517` across
seeds 18, 36, and 67, with Boussinesq worst on every seed. This is a sensitivity
baseline only; it does not promote an optimizer.

## Promotion gate

The pair candidate can be called useful only if it improves pair worst-reference
and pair mean validation relative $L_2$ on at least two of three seeds, has no
seed-level worst-reference regression larger than `0.0005`, and does not rely on
post-hoc threshold selection. The three-reference result remains the primary
claim regardless of the pair outcome.

If the pair candidate passes, describe it as a **high-fidelity two-reference
sensitivity result**. If it fails, retain all three references and report that
the optimizer signal is not rescued by removing the lower-resolution reference.

The existing prior-test and reserved fresh-test pools remain closed for this
decision. This plan authorizes no data generation or final-test evaluation.
