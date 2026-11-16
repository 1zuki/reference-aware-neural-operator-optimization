# Post-Adam reference update-alignment pilot

This report records the first train/validation-only screen of the
post-Adam reference update-alignment policy. The equal-reference AdamW
baseline remains the null. The reserved fresh-test pool stays closed.

## Protocol

The screen uses the parent-compatible row sampler, the fixed conditioned FNO,
the same AdamW learning-rate schedule, four epochs, and seeds `18`, `36`, and
`67`. Each epoch uses 50 balanced train batches. The baseline and candidate
share the same checkpoint metric and validation loader. The candidate computes
three reference gradients per batch and applies a bounded correction only when
the reconstructed AdamW update has a positive first-order loss change for a
reference.

An inactive-policy real parent-row smoke comparison produced a maximum model
parameter difference of `2.17e-06` and parameter L2 difference of `2.10e-05`
after one batch. The paths are numerically near-equivalent, with small
differences from per-reference gradient reduction order rather than a separate
optimization rule.

## Results

| seed | baseline worst rel. L2 | update-alignment worst rel. L2 | delta | baseline mean rel. L2 | update-alignment mean rel. L2 | delta |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 18 | 0.605350315 | 0.604849755 | -0.000500560 | 0.576580223 | 0.576236060 | -0.000344163 |
| 36 | 0.584987498 | 0.583961360 | -0.001026138 | 0.552545981 | 0.551805469 | -0.000740512 |
| 67 | 0.598677801 | 0.598562180 | -0.000115622 | 0.569890921 | 0.569261792 | -0.000629129 |

All three seeds improved on both reported validation summaries. The paired
mean delta was `-0.000547440` for worst-reference relative `L2` and
`-0.000571268` for mean-reference relative `L2`. A three-seed t interval for
the worst-reference delta was approximately `[-0.001280, 0.000185]`, so this
screen does not establish a reliable worst-reference improvement. The same
interval for the mean-reference delta was approximately
`[-0.000899, -0.000244]`, but the short 50-batch budget limits its scope.

The candidate used 150 backward passes per epoch versus 50 for the baseline.
At the selected epoch, candidate train time was 2.38×, 1.99×, and 2.33× the
baseline time for seeds 18, 36, and 67. The alignment gate averaged 0.32,
0.20, and 0.36 activations per batch at the selected epoch.

## Full confirmation

The full confirmation re-used the existing parent-row baseline runs with 476
train batches per epoch and ran the candidate for four epochs under the same
architecture, schedule, checkpoint rule, and seeds.

| seed | baseline worst rel. L2 | candidate worst rel. L2 | delta | baseline mean rel. L2 | candidate mean rel. L2 | delta |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 18 | 0.342430169 | 0.341879051 | -0.000551118 | 0.314127871 | 0.313589978 | -0.000537892 |
| 36 | 0.343852954 | 0.343901550 | +0.000048596 | 0.315292313 | 0.315199487 | -0.000092827 |
| 67 | 0.341424103 | 0.340379204 | -0.001044899 | 0.312174329 | 0.311142337 | -0.001031992 |

The candidate improved worst-reference relative `L2` on two of three seeds and
improved mean-reference relative `L2` on all three. The paired mean delta was
`-0.000515807` for worst-reference relative `L2` and `-0.000554237` for
mean-reference relative `L2`. Approximate three-seed 95% paired intervals were
`[-0.001393, 0.000362]` and `[-0.001307, 0.000199]`, respectively. Both
intervals include zero.

The candidate used 1,428 backward passes per epoch versus 476 for the
baseline. At the selected epoch, candidate train time was 2.00×, 1.47×, and
1.68× the baseline time for seeds 18, 36, and 67. The alignment gate averaged
0.307, 0.345, and 0.277 activations per batch. The candidate corrections were
bounded by the configured 25% step-norm cap.

## Decision

The full confirmation shows a small, mixed validation effect with a substantial
compute cost. It is not strong enough for a method claim or fresh-test access.
Keep the policy as a reproducible applied-update comparator and do not tune it
against the reserved test pool. A stronger claim requires a new hypothesis,
more independent seeds or a second benchmark, and an explicit compute-matched
analysis.

## Reproduction

```bash
.venv/bin/python scripts/run_update_alignment_pilot.py \
  --config configs/experiment/reference_update_alignment_parent_screen.yaml \
  --device cuda
```

The machine-readable summary is written to
`experiments/reference_update_alignment_parent_screen/pilot_summary.json`.

The full confirmation summary is written to
`experiments/reference_update_alignment_parent_confirmation/pilot_summary.json`.
