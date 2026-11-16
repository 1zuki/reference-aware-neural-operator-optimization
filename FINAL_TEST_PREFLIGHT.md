# Fresh final-test preflight

The optimizer choices are frozen through the preregistered proposal-blend
replication. The fresh-test reservation remains valid and unopened.

## Verified state

- Reservation status: `reserved_not_generated`.
- Candidate scenario seed: `1729`.
- Candidate scenario count: `2500`.
- Parent commit and generation/preprocessing config hashes pass the reservation
  validator.
- The reserved raw root does not exist.
- The existing pooled-reference test root is present as prior-test evidence.
- No final-test generation or evaluation process is running.

## Local resource constraint

The current filesystem has about `22 GB` available. The parent data tree uses
about `91 GB`, including approximately `57 GB` of processed pooled-reference
data. Available RAM is about `4 GB`, with swap already heavily used. The fresh
generation writes three numerical-reference outputs, manifests, and a new
processed root. The local machine is not a suitable target for an unbounded
one-time generation without first provisioning more storage and memory.

## Validation command

```bash
.venv/bin/python scripts/validate_fresh_test_reservation.py \
  --parent-root tsunami-surrogate
```

## Generation sequence on a larger target

Run from the parent checkout after copying the repository and preserving the
reservation file:

```bash
python scripts/make_dataset.py \
  --config /path/to/resolved/fresh_test_1729_dataset.yaml \
  --continue

python src/data_gen/preprocess.py \
  --config /path/to/resolved/fresh_test_1729_preprocess.yaml
```

Create the two resolved configs from the frozen parent templates with the
reservation overrides before running these commands. The overrides must be
applied exactly as recorded in
`configs/benchmark/fresh_final_test_reservation.yaml`. Independently verify the
new scenario manifest, train/validation/test overlap checks, shard hashes,
normalization lineage, and processed reference roster before evaluating the
frozen baseline and proposal-blend checkpoints.

Materialize the resolved configs without generating data:

```bash
.venv/bin/python scripts/prepare_fresh_test_configs.py \
  --parent-root tsunami-surrogate \
  --storage-root /mnt/Windows/tsunami-surrogate-rebuild \
  --output-dir /path/to/fresh-test-configs
```

The command writes a resolution manifest, relocates reserved `data/` outputs
under the larger storage target, and prints the exact generation and
preprocessing commands for that target.

No local generation was started during this preflight.
