# Corrected finite-step proposal screen

The exact finite-step branch was corrected before interpreting its results. The
earlier prototype compared candidates with the pre-update loss and used raw
worst loss instead of the first-order gate's normalized worst-reference
change. Those results are invalid for a curvature comparison and remain only
as ignored local artifacts.

The corrected branch evaluates the baseline AdamW proposal and every blended
candidate at `theta + delta`, restores parameters in a `finally` block, and
selects with the same normalized finite loss-change scale as the first-order
gate. It is train/validation-only with four epochs, 50 train batches, and
seeds `18`, `36`, and `67`. The fresh test remains closed.

The machine-readable results are in
[`FINITE_STEP_PROPOSAL_CORRECTED_SCREEN.json`](FINITE_STEP_PROPOSAL_CORRECTED_SCREEN.json).

| seed | baseline worst | first-order blend worst | corrected finite-step worst | baseline mean | first-order blend mean | corrected finite-step mean |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 18 | 0.605350 | 0.601422 | 0.601588 | 0.576580 | 0.573152 | 0.573425 |
| 36 | 0.584987 | 0.582685 | 0.582239 | 0.552546 | 0.550278 | 0.549791 |
| 67 | 0.598678 | 0.597249 | 0.597747 | 0.569891 | 0.567098 | 0.567404 |

The corrected gate improves over baseline on all three seeds, but it beats the
first-order blend only on seed 36. The first-order blend remains better on
seeds 18 and 67. Corrected finite-step training uses 250 forward passes per
epoch versus 50 for baseline and first-order accounting, with roughly 1.5x the
first-order wall time. This is a useful controlled comparator and a negative
result for replacing the current first-order gate, not a confirmed new
optimizer contribution.

The opt-in implementation is exposed by
`policy: finite_step_worst_reference`; it must not be promoted to the default
policy without a new preregistered comparison.
