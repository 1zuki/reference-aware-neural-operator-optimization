# Adam-space worst-reference proposal blend

This report records the second applied-update candidate. It forms the next
AdamW proposal for each solver reference, tests bounded blends against the
equal-reference AdamW proposal, and applies a blend only when it reduces the
worst first-order reference loss change. The equal-reference parent-row AdamW
run remains the null. The reserved fresh-test pool stays closed.

## Protocol

The exploratory screen uses the parent-compatible row sampler, the fixed
conditioned FNO, four epochs, 50 balanced train batches per epoch, and seeds
`18`, `36`, and `67`. The full confirmation uses 476 batches per epoch and
reuses the existing four-epoch parent-row baseline runs. The candidate uses a
50/50 blend between the equal AdamW proposal and one reference-specific AdamW
proposal. Selection uses only the current train batch's first-order reference
loss changes and preserves the model's normal AdamW moment update.

## Exploratory screen

| seed | baseline worst rel. L2 | proposal-blend worst rel. L2 | delta | baseline mean rel. L2 | proposal-blend mean rel. L2 | delta |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 18 | 0.605350315 | 0.601421653 | -0.003928662 | 0.576580223 | 0.573151559 | -0.003428663 |
| 36 | 0.584987498 | 0.582684828 | -0.002302670 | 0.552545981 | 0.550277755 | -0.002268226 |
| 67 | 0.598677801 | 0.597248622 | -0.001429179 | 0.569890921 | 0.567098001 | -0.002792921 |

Every reference improved in this short screen. The paired mean deltas were
`-0.002554` for worst-reference relative `L2` and `-0.002830` for
mean-reference relative `L2`. The blend gate activated on about 44% to 56% of
batches. Runtime was about 2.3× the baseline because the candidate computes
three reference gradients per batch.

## Full confirmation

| seed | baseline worst rel. L2 | proposal-blend worst rel. L2 | delta | baseline mean rel. L2 | proposal-blend mean rel. L2 | delta |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 18 | 0.342430170 | 0.340492091 | -0.001938079 | 0.314127871 | 0.312424573 | -0.001703298 |
| 36 | 0.343852954 | 0.342497072 | -0.001355882 | 0.315292313 | 0.313978607 | -0.001313707 |
| 67 | 0.341424103 | 0.341838776 | +0.000414673 | 0.312174329 | 0.312484891 | +0.000310562 |

The candidate improved worst-reference relative `L2` on two of three seeds.
The paired mean delta was `-0.000960` with approximate 95% interval
`[-0.004004, 0.002084]` using `df=2`. Mean-reference relative `L2` had a
paired mean delta of `-0.000902` with interval `[-0.003556, 0.001751]` using
`df=2`. Both intervals include zero. The candidate used 1,428 backward passes
per epoch versus 476 for the baseline, with selected-epoch runtimes of 269.5s,
261.3s, and 259.9s for seeds 18, 36, and 67.

The seed-67 regression shows that the current first-order selection rule does
not reliably transfer from train-batch geometry to validation error. Keep this
candidate as the strongest applied-update comparator. Do not claim a confirmed
optimizer improvement or open the fresh-test pool.

An exact finite-step variant was evaluated as a controlled follow-up. After
correcting the evaluator to include the baseline AdamW proposal and matching
the normalized finite loss-change scale, it improved over baseline on all
three seeds but beat the first-order blend on only seed 36. It also required
250 forward passes per epoch versus 50 for the first-order screen. The branch
is retained as an opt-in comparator and does not replace the current strongest
proposal-blend result. See
[`FINITE_STEP_PROPOSAL_CORRECTED_SCREEN.md`](FINITE_STEP_PROPOSAL_CORRECTED_SCREEN.md).

The finite-step audit provides the local mechanism check that was missing from
the initial two-batch geometry audit. Across 50 train batches for each of
seeds `18`, `36`, and `67`, the first-order score correlated with the exact
finite AdamW loss change at `0.984` to `0.999` across references. MUSCL-HR and
Boussinesq had 96% to 98% sign agreement. Hydrostatic was weaker, with 78% to
96% sign agreement, and seed 18 predicted a small improvement while the exact
finite step was slightly harmful on average. This supports the score as a
local ranking diagnostic while explaining why it cannot guarantee validation
improvement. The full table and machine-readable summary are in
[`UPDATE_GEOMETRY_FINITE_STEP_AUDIT.md`](UPDATE_GEOMETRY_FINITE_STEP_AUDIT.md)
and [`UPDATE_GEOMETRY_FINITE_STEP_AUDIT.json`](UPDATE_GEOMETRY_FINITE_STEP_AUDIT.json).

## Conservative and absolute-score checks

A 25% blend reduced the size of the seed-67 regression in the exploratory
screen, but the full confirmation remained mixed:

| seed | baseline worst rel. L2 | 25% blend worst rel. L2 | delta |
| ---: | ---: | ---: | ---: |
| 18 | 0.342430170 | 0.341200821 | -0.001229349 |
| 36 | 0.343852954 | 0.343871883 | +0.000018928 |
| 67 | 0.341424103 | 0.341745223 | +0.000321119 |

The paired mean delta was `-0.000296` with an interval of approximately
`[-0.002338, 0.001746]` using `df=2`. A separate 50-batch screen scored proposals using
absolute first-order loss changes instead of gradient-normalized changes. It
improved seeds 18 and 36, while seed 67 regressed by `+0.001083` on
worst-reference relative `L2`. Both checks leave the normalized 50% proposal
blend as the strongest comparator, with no confirmed optimizer improvement.

## Independent-seed replication

Two additional seeds were screened with the same 50-batch protocol and then
run through the full 476-batch confirmation.

| seed | baseline worst rel. L2 | proposal-blend worst rel. L2 | delta | baseline mean rel. L2 | proposal-blend mean rel. L2 | delta |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1729 | 0.346936474 | 0.344113354 | -0.002823120 | 0.318288592 | 0.315455759 | -0.002832832 |
| 2718 | 0.352205895 | 0.349225891 | -0.002980005 | 0.322261458 | 0.319321195 | -0.002940263 |

Both independent seeds improved on both metrics. The candidate used 5,712
backward passes versus 1,904 for the baseline and about 2.3× the train wall
time. The two-seed paired intervals are descriptive and have `df=1`, so they
are weak evidence on their own.

Combining the original three seeds with the two replication seeds gives five
paired seeds. Worst-reference relative `L2` has mean delta `-0.001736` and a
two-sided 95% interval `[-0.003441, -0.000032]` using `df=4`. Mean-reference
relative `L2` has mean delta `-0.001696` with interval
`[-0.003340, -0.000052]`. This pooled result is exploratory because the two
replication seeds were chosen after inspecting the original three-seed result.
It supports a larger preregistered replication, while the compute cost and
seed-67 regression remain part of the claim.

## Reproduction

```bash
.venv/bin/python scripts/run_update_alignment_pilot.py \
  --config configs/experiment/reference_proposal_blend_parent_screen.yaml \
  --device cuda
```

The full confirmation uses
`configs/experiment/reference_proposal_blend_parent_confirmation.yaml`.
Machine-readable results are stored under
`experiments/reference_proposal_blend_parent_confirmation/`.

The independent-seed confirmation uses
`configs/experiment/reference_proposal_blend_replication_confirmation.yaml`.
The reproducible paired comparison is generated with
`scripts/summarize_optimizer_comparison.py`.

## Preregistered replication

The fixed protocol in
[`PREREGISTERED_PROPOSAL_BLEND_REPLICATION.md`](PREREGISTERED_PROPOSAL_BLEND_REPLICATION.md)
was run after the document was committed. All three frozen seeds improved on
both metrics:

| seed | baseline worst rel. L2 | proposal-blend worst rel. L2 | delta | baseline mean rel. L2 | proposal-blend mean rel. L2 | delta |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 31415 | 0.348645207 | 0.345971931 | -0.002673276 | 0.320466313 | 0.317890989 | -0.002575325 |
| 271828 | 0.354032588 | 0.353250501 | -0.000782088 | 0.324953763 | 0.323924823 | -0.001028940 |
| 65537 | 0.354345898 | 0.352343236 | -0.002002663 | 0.323919856 | 0.322115883 | -0.001803974 |

The preregistered worst-reference mean delta was `-0.001819` with a corrected
two-sided 95% interval `[-0.004201, 0.000563]` using `df=2`. The
mean-reference delta was `-0.001803` with interval
`[-0.003724, 0.000118]`. All three seeds improved, but both intervals include
zero. The candidate used 5,712 backward passes versus 1,904 for the baseline
and about 2.3× the train wall time.

The same comparison is preserved as a machine-readable, contract-checked
artifact in
[`PREREGISTERED_PROPOSAL_BLEND_COMPARISON.json`](PREREGISTERED_PROPOSAL_BLEND_COMPARISON.json),
generated by `scripts/summarize_optimizer_comparison.py`.

This is the first result collected under a fixed seed and analysis rule. It
supports the proposal blend as a serious candidate for a larger study. The
single-benchmark evidence still does not support a universal optimizer claim or
automatic fresh-test access.
