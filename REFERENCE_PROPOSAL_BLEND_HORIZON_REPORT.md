# Validation horizon audit for the proposal blend

This audit decomposes the preregistered replication by numerical reference and
requested output horizon. It uses the fixed validation split and the selected
`best.pt` checkpoint from each of the six preregistered runs. The fresh-test
pool remains closed.

## Aggregate reference results

| seed | Hydrostatic delta | MUSCL-HR delta | Boussinesq delta |
| ---: | ---: | ---: | ---: |
| 31415 | -0.002848 | -0.002205 | -0.002673 |
| 271828 | -0.000976 | -0.001328 | -0.000782 |
| 65537 | -0.000959 | -0.002450 | -0.002003 |

The candidate improves every reference for every preregistered seed. The
largest average reference improvement is for MUSCL-HR, followed by Hydrostatic
and Boussinesq.

## Horizon results

| reference | mean horizon delta | improved horizons |
| --- | ---: | ---: |
| Hydrostatic | -0.002703 | 90.0% |
| MUSCL-HR | -0.002821 | 90.7% |
| Boussinesq | -0.001993 | 84.7% |

The improvements are distributed across the trajectory. A small number of
early horizons regress for some seeds, while later horizons account for many
of the largest reductions. The audit supports a broad reference-conditioned
effect over the requested horizon range rather than a single-time artifact.

## Reproduction

```bash
.venv/bin/python scripts/analyze_reference_horizon.py \
  --baseline experiments/reference_proposal_blend_preregistered_confirmation/baseline/seed_31415 \
  --candidate experiments/reference_proposal_blend_preregistered_confirmation/proposal_blend/seed_31415 \
  --baseline experiments/reference_proposal_blend_preregistered_confirmation/baseline/seed_271828 \
  --candidate experiments/reference_proposal_blend_preregistered_confirmation/proposal_blend/seed_271828 \
  --baseline experiments/reference_proposal_blend_preregistered_confirmation/baseline/seed_65537 \
  --candidate experiments/reference_proposal_blend_preregistered_confirmation/proposal_blend/seed_65537 \
  --output experiments/reference_proposal_blend_preregistered_confirmation/horizon_comparison.json \
  --device cuda
```
