# Conditioned baseline and null-result report

This report records the current stopping point after Gate A and the full R0
signal analysis. It is a valid project result; no optimizer claim is made.

## Evidence

Gate A used 12 train/validation-only runs across conditioned, anonymous,
shared-trunk/reference-head, and independent controls. The paired review did
not support a sharing-cost claim. The conditioned-minus-independent overall
difference was `-0.00317882` with 95% interval `[-0.00784836, 0.00149072]`.
The conditioned-minus-shared-trunk/heads difference was `-0.004145` with 95%
interval `[-0.0131232, 0.00483319]`.

R0 then evaluated relative matched-reference disagreement on all 10,000 train
and 1,000 validation scenarios using the fixed conditioned seed-18 AdamW
checkpoint. The control predicted baseline per-reference, per-horizon RMSE
from target energy, source amplitude, source spatial variance, horizon,
reference identity, and single-reference target difficulty. The augmented model
added disagreement. Risk cutpoints were fit on train and applied to validation;
uncertainty was grouped by scenario.

| R0 result | value |
| --- | ---: |
| control validation RMSE | 0.158581806 |
| disagreement validation RMSE | 0.158582166 |
| augmented minus control | +0.000000360 |
| grouped scenario bootstrap 95% interval | [-0.000375107, 0.000417930] |
| shuffled disagreement delta | +0.000000457 |
| risk slope | -0.141448661 |
| risk pattern | non-monotonic |

## Decision

The evidence does not support an actionable disagreement signal. The DCRP
allocation branch stops. The conditioned AdamW model is the primary baseline
and the project deliverable is a controlled null/diagnostic study.

Do not run R1 allocation training, tune a method from the final-test split, or
open the reserved fresh-test pool. A later continuation can propose a new
hypothesis, but it must be treated as a new branch with its own evidence gate.

## Reproduction

The full report is generated with:

```bash
python scripts/run_r0_parent_baseline.py \
  --config experiments/gate_a/conditioned_equal_updates/seed_18/config.yaml \
  --checkpoint experiments/gate_a/conditioned_equal_updates/seed_18/best.pt \
  --output experiments/r0_signal/conditioned_seed18_full/report.json \
  --device cuda --batch-size 8 --bootstrap-samples 1000 --seed 1729
```

The command reads only the external parent train and validation roots. The
machine-readable report remains ignored because it contains derived local
experiment output; this tracked document records the decision and the exact
summary values.
