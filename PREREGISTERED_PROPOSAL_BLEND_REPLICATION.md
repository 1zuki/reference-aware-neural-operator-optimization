# Preregistered proposal-blend replication

This file freezes the next optimizer replication before its runs begin. The
previous five-seed result was exploratory because two replication seeds were
chosen after inspecting the original three-seed result. This replication uses
new seeds and a fixed analysis rule.

## Hypothesis

Under the parent-compatible row protocol, the normalized 50% Adam-space
worst-reference proposal blend will reduce validation worst-reference relative
`L2` compared with equal-reference AdamW at the same number of optimizer
steps.

## Frozen protocol

- Seeds: `31415`, `271828`, and `65537`.
- Conditions: ordinary equal-reference AdamW and `proposal_blend`.
- Data: the existing conditioned parent train and validation roots only.
- Batch protocol: parent-compatible independent rows, 63 rows per batch, 476
  train batches per epoch.
- Training horizon: four epochs.
- Architecture, normalization, horizon-weighted MSE, learning-rate schedule,
  weight decay, gradient clipping, and persistent loader settings come from
  `reference_proposal_blend_parent_screen.yaml`.
- Candidate policy: `blend_fraction=0.5`,
  `normalize_reference_change=true`, and `min_improvement=1e-8`.
- Checkpoint selection: the configured `val_rel_l2` minimum with the existing
  `min_delta` rule.
- Primary metric: `worst_reference_rel_l2` at the selected checkpoint.
- Secondary metric: `mean_reference_rel_l2` at the selected checkpoint.
- Difference: candidate minus baseline for the same seed.
- Uncertainty: two-sided Student-t interval over paired seed differences using
  `df = n - 1`. The interval is descriptive because the seeds are model
  initialization replications, not independent dataset splits.
- Resource reporting: total backward passes, optimizer steps, and train wall
  time for each condition.

No seed, policy parameter, checkpoint metric, or outcome rule will change after
the first run starts. The reserved fresh-test pool remains closed.

## Reproduction

```bash
.venv/bin/python scripts/run_update_alignment_pilot.py \
  --config configs/experiment/reference_proposal_blend_preregistered_confirmation.yaml \
  --device cuda
```

The paired analysis will use `scripts/summarize_optimizer_comparison.py` on the
six completed run directories.
