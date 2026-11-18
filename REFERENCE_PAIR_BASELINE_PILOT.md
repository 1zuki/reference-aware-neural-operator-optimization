# MUSCL-HR/Boussinesq pair baseline pilot

## Scope

This is a train/validation-only sensitivity pilot. It keeps Hydrostatic in the
primary three-reference benchmark and does not read or generate the reserved
fresh-test pool.

The existing anonymous pooled shards are filtered to MUSCL-HR and Boussinesq
rows. The retained solver IDs are remapped locally to `0` and `1` for the same
solver-conditioned FNO architecture. Each batch contains 21 rows from each
reference (`batch_size=42`), giving 476 batches per epoch. The fixed seeds are
18, 36, and 67; the pilot runs four epochs per seed.

The setup diagnostic passed before training. Train contains 10,000 rows per
retained reference across 10,000 matched scenarios; validation contains 1,000
rows per retained reference across 1,000 matched scenarios. Eight matched input
records per split passed the physical-input identity check, and four sampled
batches per split passed the 21/21 balance check. The physical
MUSCL-HR/Boussinesq target-gap RMSE is `0.003034` on train and `0.002989` on
validation.

## Results

The reported checkpoint is the best validation worst-reference relative $L_2$
within the four-epoch pilot. `reference_0` is MUSCL-HR and `reference_1` is
Boussinesq.

| seed | best epoch | MUSCL-HR rel $L_2$ | Boussinesq rel $L_2$ | pair mean | pair worst |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 18 | 4 | 0.338309 | 0.344927 | 0.341618 | 0.344927 |
| 36 | 4 | 0.334232 | 0.342476 | 0.338354 | 0.342476 |
| 67 | 4 | 0.331596 | 0.343148 | 0.337372 | 0.343148 |
| **mean** | — | **0.334712** | **0.343517** | **0.339114** | **0.343517** |

Boussinesq is the worst retained reference for every seed. This confirms that
the pair objective is a meaningful sensitivity case with a different error
balance from the three-reference objective. It does not show that an optimizer
works, and it does not justify deleting Hydrostatic from the primary result.

Each seed completed 1,904 optimizer steps and four validation passes. Training
wall time was approximately 408 s, 437 s, and 442 s for seeds 18, 36, and 67,
respectively.

Nearest-reference frequency is intentionally not reported for this pilot: the
model is explicitly conditioned on the retained reference ID, so each output
has a requested target identity rather than being one anonymous compromise
output. The pairwise target gap above is the relevant geometry diagnostic.

## Artifacts

- Setup gate: `experiments/reference_pair_baseline_pilot/pair_setup_diagnostic.json`
- Pair target-gap summary: included in the setup-gate artifact
- Per-seed histories and checkpoints: `experiments/reference_pair_baseline_pilot/baseline/seed_*/`
- Machine-readable summary: `experiments/reference_pair_baseline_pilot/pilot_summary.json`
- Reproduction config: `configs/experiment/reference_pair_baseline_pilot.yaml`

The reference-conditional trust-region candidate is still excluded: its fixed
synthetic quadratic gate failed before this pilot, so no pair optimizer claim is
made from these baseline runs.
