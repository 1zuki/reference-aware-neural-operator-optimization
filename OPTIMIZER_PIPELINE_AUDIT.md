# Optimizer pipeline audit

Date: 2026-11-15

The audit covers the matched-reference data loader, model construction, loss,
gradient update, checkpointing, validation metric, parent checkpoints, and
training budget. The reserved final-test split remained closed.

## Confirmed findings

### The confirmation budget used one third of the parent data per epoch

The pooled train split contains 10,000 matched scenarios and 30,000 reference
rows. The current batch size of 21 produces 477 full batches. The confirmation
runner stopped after 157 batches, which exposed 3,297 scenarios and 9,891
reference rows per epoch.

The original parent matrix processed 29,988 reference rows and 476 updates per
epoch. The local confirmation therefore used a different epoch definition even
though its total update count over 256 epochs was similar. This explains the
weak early convergence and makes direct epoch-by-epoch comparisons misleading.

The fair pilot config is configs/experiment/reference_gradient_parent_confirmation_fair.yaml.

### The gated update targets a different quantity from the reported metric

The training loss is horizon-weighted MSE. The checkpoint metric is the maximum
of aggregated relative L2 errors across references. Inverse-gradient weighting
changes update direction when norms are imbalanced. It does not directly
minimize the worst-reference metric or guarantee a lower mean loss.

The hard reference also tends to have the larger gradient norm. Inverse-norm
weighting can therefore reduce the update assigned to the reference that has
the larger validation error. The full-budget runs showed this pattern.

### The gate is active almost all the time

The old gated runs activated the gate in about 96 percent of epochs. The
mechanism behaves like a persistent alternative optimizer, rather than an
occasional correction around equal AdamW.

### Parent checkpoints are compatible and useful as warm starts

The original conditioned checkpoints use the same FNO width, depth, Fourier
modes, padding, four-channel solver-conditioned input, and 50-channel target.
Their state keys differ only by the wrapper names used by the current model.
The runner now loads both checkpoint schemas and remaps the parent FNO keys.

Direct validation of the parent checkpoints on the current split gives
worst-reference relative L2 values between 0.2634 and 0.2649. The completed
fresh baselines reach approximately 0.2614 to 0.2624. Parent reuse reduces the
initial error and shortens the path to the useful region, but it does not
improve final quality by itself.

Resetting AdamW to 5e-4 after loading a parent checkpoint caused an immediate
validation regression. A low-rate warm start at 5e-5 reached near-final
quality within two to four epochs, but the three-seed pilot did not beat the
fresh 256-epoch baselines.

### The loss-aware extension is seed-sensitive

The fair four-epoch pilot used all 30,000 reference rows per epoch. The
loss-aware gated update performed 1,431 backward passes per epoch, while the
baseline performed 477.

| Seed | Baseline worst relative L2 | Gated worst relative L2 | Change |
| ---: | ---: | ---: | ---: |
| 18 | 0.371905 | 0.371431 | -0.127% |
| 36 | 0.367762 | 0.369384 | +0.441% |
| 67 | 0.369617 | 0.370562 | +0.255% |

The candidate improves seed 18 and regresses seeds 36 and 67. The result does
not justify a full expensive confirmation of this optimizer.

The pilot output is under the ignored experiments/reference_gradient_fair_full_pilot/ directory.

## Implementation changes

src/training/runner.py now supports init_checkpoint for fresh runs. It loads
the current checkpoint schema and the original parent schema, then fails closed
when model shapes do not match. The loader cache and persistent worker changes
remain available for the fair runs.

The loss-aware reference weighting and its tests remain in
src/training/reference_gradient.py and tests/test_reference_gradient.py.
The targeted test suite passed with 12 tests.

## Decisions

Use the full 477-batch epoch for the next confirmation protocol. Treat the
157-batch runs as a partial-budget study. Keep equal AdamW as the primary
baseline. Retain parent checkpoint loading as a reproducible warm-start path
for convergence and compute studies. Stop the current loss-aware
reference-gradient method unless a new hypothesis changes its update rule and
has a predeclared metric gate.

The reserved final-test split remains closed.

## Completed fair baseline audit

The baseline artifacts under
experiments/reference_gradient_parent_confirmation_fair/baseline/ contain
three completed runs.

| Seed | Last epoch | Best epoch | Best worst-reference relative L2 |
| ---: | ---: | ---: | ---: |
| 18 | 48 | 44 | 0.266674 |
| 36 | 36 | 32 | 0.271782 |
| 67 | 18 | 14 | 0.291613 |

The old baseline_confirmation.log contains an OOM traceback from duplicate
writers left after a system restart. The final run artifacts completed after
those processes were removed. The traceback does not invalidate the three
saved runs.

The next reproducible comparison should use the parent sampler and the parent
overall checkpoint metric in a separate baseline lane. The current matched
scenario lane should be retained for the reference-aware optimizer study.

## Parent comparison caveats

The current fair baseline selects checkpoints with val_worst_reference_rel_l2.
The original parent matrix selects with overall val_rel_l2. The selected epochs
therefore answer different model-selection questions.

The current pooled adapter emits 21 matched scenarios per batch and expands
each scenario across its three references. The parent sampler emits 63
independent rows per batch with 21 rows from each solver. Both epochs cover
30,000 reference rows, but the current updates contain one third as many
independent scenarios per optimizer step. This changes gradient noise and can
change convergence even when the epoch row count matches.

## Parent-row parity result

The parent-compatible row lane is now implemented in
`src/data/pooled_adapter.py`, `src/data/reference_dataset.py`, and
`src/training/engine.py`. It exposes independent solver rows, emits 476
balanced batches of 63 rows, and preserves all three per-reference validation
metrics. A metadata-only solver index avoids scanning every tensor during
loader construction.

The three-seed four-epoch parity pilot is recorded in
`PARENT_ROW_PARITY_REPORT.md`. Epoch-4 worst-reference relative L2 was 0.342430,
0.343853, and 0.341424 for seeds 18, 36, and 67. The matched-scenario fair
baseline was 0.351042, 0.350205, and 0.355658 at the same epoch. The row lane
also tracks the original parent global metric more closely. The prior weak
optimizer comparison was therefore confounded by the sampler and must not be
treated as a clean optimizer result.

The next fair comparison is equal AdamW versus one candidate on the parent-row
lane, with the same seeds, batch budget, checkpoint metric, and closed test
split. The candidate is staged in
`configs/experiment/reference_gradient_parent_row_pilot.yaml`. The candidate
is not promoted from the existing matched-scenario pilot.

## Corrected candidate result

The parent-row gated candidate screen is recorded in
`REFERENCE_GRADIENT_PARENT_ROW_REPORT.md`. It improves worst-reference
relative L2 for seed 18 by 0.001450, but regresses seeds 36 and 67 by 0.001569
and 0.000926. The mean paired change is +0.000348, with only one of three
seeds improving. The candidate also uses 1,428 backward passes per epoch and
costs 1.45x to 1.69x the equal-AdamW null.

The corrected branch therefore fails the predeclared improvement gate. Do not
run the full confirmation. The supported baseline is equal AdamW with the
parent-compatible independent-row sampler; the gradient-balancing code remains
available as a transparent comparator.
