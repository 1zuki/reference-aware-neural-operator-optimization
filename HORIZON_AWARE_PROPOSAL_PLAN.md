# Horizon-aware proposal experiment plan

This is a predeclared follow-up to the train-only horizon audit. It is a
hypothesis and experiment design, not an implemented result.

## Hypothesis

The current proposal gate scores each reference as one scalar. The audit shows
that a selected update can improve an early horizon while increasing the
middle or late Boussinesq error. Selecting candidates with a reference-horizon
score may reduce this mismatch.

## Candidate mechanism

For each bounded Adam-space candidate, evaluate the temporary update on the
current training batch. For each reference `r` and horizon `h`, compute the
finite change in horizon MSE and normalize it by the pre-update horizon loss:

```text
delta[r,h] = (loss_after[r,h] - loss_before[r,h]) / max(loss_before[r,h], eps)
score(candidate) = max_r,h delta[r,h]
```

Select the candidate with the smallest score only when it beats the baseline
proposal by a fixed minimum improvement. The candidate family remains the
existing 50% Adam-space blend, so the experiment changes the score rather than
the update budget or model capacity.

## Required controls

1. Equal AdamW baseline.
2. Existing first-order worst-reference proposal blend.
3. Corrected scalar finite-step comparator.
4. Horizon-aware finite-step proposal candidate.

All conditions must use the same parent-row sampler, architecture, optimizer
schedule, checkpoint metric, seeds, and 50-batch screen budget. A loss-only
robust control is required before treating a horizon-aware gain as a
reference-specific effect.

## Improvement gate

The horizon-aware candidate can continue only if, across seeds `18`, `36`, and
`67`, it satisfies all of these rules:

- worst-reference validation relative `L2` improves on at least two seeds;
- mean-reference validation relative `L2` has no positive paired mean delta;
- the result is no worse than the first-order blend on the predeclared worst
  metric by more than `0.0005` on any seed;
- the extra forward-pass cost is reported and accepted as part of the method;
- no validation-based tuning occurs after the comparison is started.

If the gate fails, retain the horizon audit as a diagnostic and stop the branch.
Do not open the fresh test for this screen.

## Implementation boundary

The implementation should be opt-in, fail closed on non-finite candidate
losses, restore parameters and model mode in `finally` blocks, and record the
candidate score, selected reference, selected horizon, gate rate, and forward
passes. The default optimizer remains equal AdamW until this protocol passes.

The one-epoch, 10-batch seed-18 smoke completed without numerical failures but
was slightly worse than equal AdamW (`0.997485` versus `0.997440`). No larger
campaign is justified by that smoke alone.
