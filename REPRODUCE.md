# Reproduce the current evidence

Run commands from the repository root. The commands below use the project
virtual environment and keep the parent `tsunami-surrogate` checkout separate.
All optimizer pilots and confirmations reject test paths through their config
gate. The fresh final-test split remains closed.

## Checks

```bash
./.venv/bin/ruff check .
./.venv/bin/ruff format --check .
./.venv/bin/pytest -q
```

The current repository passes 90 tests.

## Loss-only robust control

The named loss-only robust control has a train/validation-only pilot
configuration. It has no committed result yet:

```bash
./.venv/bin/python scripts/train.py \
  --config configs/experiment/worst_reference_parent_pilot.yaml \
  --device cuda
```

Run it only as a matched comparison against equal AdamW and the proposal
comparator. The fresh final-test split remains closed.

## Proposal-blend screen

```bash
./.venv/bin/python scripts/run_update_alignment_pilot.py \
  --config configs/experiment/reference_proposal_blend_parent_screen.yaml \
  --device cuda
```

The screen uses 50 train batches per epoch. Its outputs are written under the
ignored `experiments/reference_proposal_blend_parent_screen/` directory.

## Preregistered confirmation summary

The fixed replication uses seeds `31415`, `271828`, and `65537`. Recompute the
paired report with:

```bash
./.venv/bin/python scripts/summarize_optimizer_comparison.py \
  --pair experiments/reference_proposal_blend_preregistered_confirmation/baseline/seed_31415 \
         experiments/reference_proposal_blend_preregistered_confirmation/proposal_blend/seed_31415 \
  --pair experiments/reference_proposal_blend_preregistered_confirmation/baseline/seed_271828 \
         experiments/reference_proposal_blend_preregistered_confirmation/proposal_blend/seed_271828 \
  --pair experiments/reference_proposal_blend_preregistered_confirmation/baseline/seed_65537 \
         experiments/reference_proposal_blend_preregistered_confirmation/proposal_blend/seed_65537 \
  --output /tmp/preregistered_optimizer_comparison.json
```

The checked-in copy is
`PREREGISTERED_PROPOSAL_BLEND_COMPARISON.json`.

## Finite-step geometry audit

```bash
./.venv/bin/python scripts/audit_update_geometry.py \
  --config experiments/reference_proposal_blend_parent_confirmation/proposal_blend/seed_18/config.yaml \
  --checkpoint experiments/reference_proposal_blend_parent_confirmation/proposal_blend/seed_18/best.pt \
  --output /tmp/update_geometry_audit_seed18_50.json \
  --device cuda \
  --max-batches 50
```

Repeat with checkpoint seeds `36` and `67` for the full train-only geometry
audit. The aggregate evidence is in
`UPDATE_GEOMETRY_FINITE_STEP_AUDIT.json`.

## Corrected exact-gate comparator

This branch is opt-in and is retained as a comparator. It evaluates the
baseline and candidate Adam-space updates at the finite parameter step. It is
not the default optimizer.

```bash
./.venv/bin/python scripts/run_update_alignment_pilot.py \
  --config configs/experiment/reference_finite_step_proposal_parent_screen.yaml \
  --condition finite_step_proposal \
  --seed 18 \
  --device cuda
```

The corrected three-seed screen is summarized in the machine-readable
`FINITE_STEP_PROPOSAL_CORRECTED_SCREEN.json`; its historical narrative is
kept outside the tracked root notes.

## Paused fresh-test generation

The external fresh-test generation is paused after 20 complete scenarios. Do
not run it as part of ordinary reproduction. To resume it intentionally:

```bash
./.venv/bin/python scripts/resume_fresh_test_generation.py \
  --parent-root tsunami-surrogate \
  --config /mnt/Windows/tsunami-surrogate-rebuild/fresh-test-1729-configs/dataset_test_resolved.yaml \
  --workers 12 \
  --max-in-flight 12
```

Raw generation, preprocessing, overlap audits, and final evaluation are
separate gates. Partial raw outputs do not constitute final-test evidence.
