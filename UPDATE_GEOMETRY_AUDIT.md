# AdamW update-geometry audit

This audit checks whether the reference conflicts measured before the
optimizer survive the AdamW transformation that actually moves the model.
It uses the parent-compatible row baseline checkpoints after epoch 4 and two
balanced train batches per seed. The reserved validation and test pools are
not opened by the audit.

## Protocol

For each seed, the audit loads `checkpoints/last.pt`, restores the saved
AdamW moments, computes one loss and gradient for each solver reference, and
reconstructs the next AdamW proposal without mutating the checkpoint. It
reports raw-gradient norms and pairwise cosines, per-reference AdamW proposal
cosines, and the first-order loss change predicted by the equal-reference
baseline update.

The proposal reconstruction is covered by tests against a real AdamW step for
both real and complex parameters. Complex parameters matter because the FNO
contains Fourier weights.

## Results

| seed | raw gradient norm ratio | raw pairwise cosine range | AdamW proposal cosine range | baseline first-order change for all references |
| ---: | ---: | ---: | ---: | :--- |
| 18 | 3.09 | -0.300 to 0.058 | 0.591 to 0.705 | improved |
| 36 | 2.88 | 0.056 to 0.412 | 0.576 to 0.682 | improved |
| 67 | 3.80 | -0.134 to 0.249 | 0.568 to 0.681 | improved |

Across the three checkpoints, the mean raw off-diagonal cosine was `0.080`
and the mean AdamW-proposal off-diagonal cosine was `0.628`. The raw norm
ratio was between `2.88` and `3.80` for every seed. The equal-reference
baseline proposal had a negative first-order loss change for every audited
reference in every batch.

Applying the reconstructed baseline delta to a cloned model produced a
negative finite-step loss change for every audited reference as well. The
first-order prediction error was positive because the step is finite, but it
did not change the direction of any result. Per-seed actual loss changes were
`[-5.59e-05, -1.74e-04, -5.41e-04]` for seed 18,
`[-1.18e-04, -1.34e-04, -7.67e-04]` for seed 36, and
`[-1.97e-04, -7.94e-04, -6.61e-04]` for seed 67, ordered by reference.

## Interpretation

The raw gradients do contain a repeatable imbalance and occasional conflict.
The saved AdamW state substantially changes that geometry. In this audit, the
actual update direction is positively aligned with each reference-specific
AdamW proposal, and its first-order change improves all three reference losses.
This explains why inverse-norm weighting before AdamW is a weak mechanism: it
acts on a geometry that the optimizer has already transformed.

The result is diagnostic evidence, not a convergence or validation claim. The
audit samples two train batches per seed. It does not establish that an
update-level method will reduce validation relative `L2`, and it does not
justify opening the reserved test split.

## Decision

Do not run another full confirmation of the existing pre-Adam balancer. The
next candidate must operate on optimizer-transformed proposals or demonstrate
that it improves a matched validation metric under the same update budget.
The next implementation gate is a short train/validation-only comparison of
equal AdamW against an update-level reference-aware policy, preceded by a
larger train-batch geometry sample and a finite-step loss check.

## Reproduction

```bash
.venv/bin/python scripts/audit_update_geometry.py \
  --config experiments/parent_row_parity_pilot/baseline/seed_18/config.yaml \
  --checkpoint experiments/parent_row_parity_pilot/baseline/seed_18/checkpoints/last.pt \
  --output experiments/update_geometry_audit/seed_18.json \
  --device cuda --max-batches 2
```

The same command with `seed_36` or `seed_67` reproduces the other rows.
