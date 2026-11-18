# CAGrad → AdamW: frozen train/validation pilot

Authorized 2026-11-18. This is a published-rule comparator on the primary three-reference task, not a new optimizer contribution. Hydrostatic remains included; the reserved fresh test and existing raw test roots stay closed.

## Algorithm and implementation boundary

Source: Liu et al., *Conflict-Averse Gradient Descent for Multi-task Learning*, NeurIPS 2021, §3.1, Eq. (3) and Algorithm 1 ([paper](https://arxiv.org/abs/2110.14048)). The authors' three-objective implementation is `nyuv2/utils.py::cagrad` at revision `dc3d481` of [Cranial-XIX/CAGrad](https://github.com/Cranial-XIX/CAGrad/blob/dc3d48152b6196945cfd56144879b9d42353b095/nyuv2/utils.py).

For mean objective gradient g0 and simplex-weighted gradient gw, solve `min_w <gw,g0> + c*||g0||*||gw||`, then construct `g0 + c*||g0||*gw/||gw||`. The pilot fixes `c=0.4` and the authors' `rescale=1` convention (divide by `1+c²`), then clips the combined direction at norm 1 and passes it to ordinary AdamW. There is no per-reference pre-clipping or extra task-count multiplier: the parent objective is an equal mean rather than a sum. This composition is labeled CAGrad → AdamW; the paper's gradient-descent convergence theorem is not asserted for it.

The small simplex problem uses SciPy SLSQP. Compared with the source code, the implementation uniformly rescales the Gram matrix and uses analytic derivatives, explicit convergence/feasibility/stationarity checks, and `eps=1e-12` in normalized coordinates. These are declared numerical adaptations, not bitwise reproduction of the source's absolute `1e-8` stabilization. A failed solve raises an error rather than silently substituting AdamW. Complex Fourier gradients use the real part of the Hermitian product, equivalent to flattening their real and imaginary coordinates.

SciPy was added as a project dependency; the verified environment uses SciPy 1.15.3. CAGrad has no persistent state of its own. AdamW moments, scheduler, history, and the shuffled loader generator state are checkpointed. The parent row sampler additionally uses deterministic seed/epoch indexing. Resume is at the last completed epoch; an interrupted partial epoch is repeated.

## Matched design

- Conditions: `adamw`, `cagrad_adamw`, both run freshly under one configuration.
- Seeds: 18, 36, 67, reset before each condition; initial model hashes must match within seed.
- Data: existing conditioned pooled train and validation only; 10,000 train and 1,000 validation scenarios, each with three reference rows.
- Four epochs × 476 independent solver-balanced batches; batch size 63 (21 rows per reference), giving 1,904 optimizer steps per run.
- Same FNO, horizon-weighted MSE, cosine schedule, learning rate, weight decay, gradient clipping, and normalization as the parent-row pilot.
- Persistent worker and existing memory-mapped shard cache retained. No batch-size, precision, architecture, or data-allocation change.
- Selected checkpoint: `val_rel_l2` with `min_delta=0.0001`; report mean/worst/per-reference metrics at that saved checkpoint, not a separately chosen history minimum.
- Primary contrast: candidate minus baseline worst-reference normalized-target relative L2. Secondary: mean and full per-reference vector, measured passes and wall time. Two-sided descriptive paired t interval with df=2 across seeds. No tuning or selecting a different c from these results.

The paired baseline is run in this campaign rather than comparing new timing against old wall times. Equal step count is not equal compute: CAGrad uses three objective backward passes per training forward, while equal AdamW uses one. The four-epoch result measures a short budget, not convergence or equivalence. Publish every seed regardless of direction.

## Verification gate

Before launching: test the direction against an independently formed simplex dual and a dense simplex scan; check the trust-radius constraint before rescaling, explicit real/imaginary equivalence, zero/cancelled/unused gradients, all-zero c, failure handling, and gradient scales. Test a full real/complex FNO training and interrupted/resumed trajectory, and run a full-size synthetic CUDA batch. Scientific success is not defined as beating AdamW on every synthetic problem.

## Start, resume, and logs

From `/home/izu/Projects/tsu-ref-aware-optimization`:

```bash
mkdir -p experiments/cagrad_parent_pilot
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
setsid .venv/bin/python -u scripts/run_cagrad_pilot.py \
  --config configs/experiment/cagrad_parent_pilot.yaml --device cuda \
  >> experiments/cagrad_parent_pilot/pilot.log 2>&1 < /dev/null &
```

Resume incomplete runs and skip completed runs:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
setsid .venv/bin/python -u scripts/run_cagrad_pilot.py \
  --config configs/experiment/cagrad_parent_pilot.yaml --device cuda --resume \
  >> experiments/cagrad_parent_pilot/pilot.log 2>&1 < /dev/null &
```

```bash
tail -n 30 -f experiments/cagrad_parent_pilot/pilot.log
```

The script holds an exclusive output-root lock, rejects nonempty runs on a fresh start, and verifies code/config/runtime and manifest hashes on resume. Do not edit training code or this config mid-campaign. `protocol.json` freezes those hashes, and `pilot_summary.json` is refreshed after each completed run with selected-checkpoint metrics and total resources.

Verification completed before launch: 107 tests passed, including interrupted/resumed training; Ruff and compilation passed; the full configured CUDA FNO/63-row synthetic smoke passed with identical initial weights and mean losses agreeing within float32 reduction tolerance. Smoke timings include warmup and are not a benchmark. The CUDA record is `experiments/cagrad_verification/cuda_smoke.json`. No result is promoted from these implementation checks.

## Completion and recovery update — 2026-11-19

All six runs completed. The saved summary reports a mean candidate-minus-AdamW worst-reference relative-L2 change of +0.007433, with a descriptive three-seed 95% paired t interval of [+0.003004, +0.011862]; all three candidate changes are positive. These are normalized-target validation metrics at the selected checkpoints. This four-epoch campaign was a screening comparison against the earlier short pilots, not a convergence study. All six selected checkpoints are at epoch 4 and both methods are still improving there. A longer comparison needs a new matched campaign with a longer cosine schedule from initialization; extending only the candidate, or extending this already-decayed schedule, does not answer the same question.

After completion, recovery handling was patched without changing the original campaign artifacts or `protocol.json`. Metadata and checkpoints now use same-directory temporary files, file flush/fsync, atomic replacement, and directory fsync. Summary scans treat unreadable status JSON as unknown, never as completed. Under `--resume`, a run with no checkpoint and no evidence of completed epochs is preserved in a timestamped sibling directory and restarted from its original seed. Saved history, epoch diagnostics, or other artifacts prevent an automatic reset. A valid terminal checkpoint plus its matching selected checkpoint can restore missing completion metadata without retraining. Corrupt checkpoints still fail rather than being silently discarded.

The source-hash gate remains strict. The completed campaign keeps its original source hashes; further training with the patched code requires a new output root. No additional real-data training or fresh-test access was performed for this recovery update.

## Long-horizon follow-up

The completed four-epoch screen is retained as its own frozen campaign. The
long-horizon follow-up uses
`configs/experiment/cagrad_parent_256.yaml` and a new output root,
`experiments/cagrad_parent_256/`. It keeps the same three seeds, data paths,
parent-row sampler, 476 matched batches per epoch, FNO, loss, optimizer
settings, CAGrad parameters, and test-forbidden gate, while setting the cosine
schedule and checkpoint horizon to 256 epochs. Early-stopping patience is 257,
so the registered comparison runs the full horizon unless a numerical failure
occurs. Both conditions are freshly initialized within each seed pair. The
four-epoch results are not resumed or extended because doing so would continue
an already-decayed schedule and would not be a matched 256-epoch comparison.
