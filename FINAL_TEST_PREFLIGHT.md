# Fresh final-test preflight

The optimizer choices are frozen through the preregistered proposal-blend
replication. Raw generation was started on the external storage target below
and is currently paused so work can continue in the parent checkout.
Evaluation remains pending until raw generation, preprocessing, and the
independent audits complete.

## Verified state

- Reservation record: `reserved_not_generated` remains the immutable preflight
  record. The live execution state is tracked below.
- Candidate scenario seed: `1729`.
- Candidate scenario count: `2500`.
- Parent commit and generation/preprocessing config hashes pass the reservation
  validator.
- The reserved raw root contains a resumable partial generation under the
  external storage target.
- The existing pooled-reference test root is present as prior-test evidence.
- No final-test evaluation has started.

## Local resource constraint

The local root filesystem was too full for the reserved generation. The run is
using `/mnt/Windows/tsunami-surrogate-rebuild`, which has the required free
space. The machine has limited RAM, so generation uses single-threaded solver
workers and a bounded 12-worker queue.

The resolved configuration is in
`/mnt/Windows/tsunami-surrogate-rebuild/fresh-test-1729-configs/`. Generation
was paused after 20 complete three-reference scenarios. The staged solver
counts are hydrostatic `32`, MUSCL-HR `23`, and Boussinesq `20`. The timing
record is marked as an intentional interrupted run, with a backup under the
same external configuration directory. The worker override changes only
execution concurrency and leaves the frozen scientific snapshot unchanged.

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

For a resumable run with a worker-only throughput change, use the guarded
wrapper from this repository:

```bash
.venv/bin/python scripts/resume_fresh_test_generation.py \
  --parent-root tsunami-surrogate \
  --config /mnt/Windows/tsunami-surrogate-rebuild/fresh-test-1729-configs/dataset_test_resolved.yaml \
  --workers 12 \
  --max-in-flight 12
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

The raw generation is paused. The post-generation audit and preprocessing
commands must run only after the generator resumes and exits successfully.
