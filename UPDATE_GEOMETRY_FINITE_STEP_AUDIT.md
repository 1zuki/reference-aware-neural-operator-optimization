# Finite-step update-geometry audit

This audit checks whether the first-order AdamW proposal score predicts the
actual finite loss change after applying one reconstructed AdamW update. It
uses 50 train batches from each proposal-blend checkpoint at seeds `18`, `36`,
and `67`. No validation or test data is opened.

The machine-readable summary is
[`UPDATE_GEOMETRY_FINITE_STEP_AUDIT.json`](UPDATE_GEOMETRY_FINITE_STEP_AUDIT.json).
The raw per-batch outputs were produced with
`scripts/audit_update_geometry.py` and retained in the local experiment
workspace.

| seed | reference | prediction/actual correlation | sign agreement | actual improvement fraction | mean predicted change | mean actual change |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 18 | Hydrostatic | 0.984 | 78% | 44% | -0.000046 | +0.000030 |
| 18 | MUSCL-HR | 0.990 | 96% | 84% | -0.000351 | -0.000252 |
| 18 | Boussinesq | 0.993 | 96% | 96% | -0.000812 | -0.000685 |
| 36 | Hydrostatic | 0.992 | 96% | 78% | -0.000284 | -0.000222 |
| 36 | MUSCL-HR | 0.997 | 98% | 86% | -0.000627 | -0.000541 |
| 36 | Boussinesq | 0.996 | 96% | 92% | -0.000638 | -0.000511 |
| 67 | Hydrostatic | 0.998 | 92% | 82% | -0.000233 | -0.000210 |
| 67 | MUSCL-HR | 0.998 | 98% | 86% | -0.000234 | -0.000204 |
| 67 | Boussinesq | 0.999 | 98% | 94% | -0.000572 | -0.000531 |

The score is a good local ranking signal for the MUSCL-HR and Boussinesq
references. Hydrostatic is the failure mode: seed 18 predicts a small
improvement while the exact finite step is slightly harmful, and its sign
agreement is only 78%. This explains why the proposal blend can improve the
training-batch objective while still showing a seed-specific validation
regression. The audit supports using exact finite-step checks as a diagnostic,
but it does not turn the current proposal blend into a confirmed optimizer.

Reproduce one seed with:

```bash
.venv/bin/python scripts/audit_update_geometry.py \
  --config experiments/reference_proposal_blend_parent_confirmation/proposal_blend/seed_18/config.yaml \
  --checkpoint experiments/reference_proposal_blend_parent_confirmation/proposal_blend/seed_18/best.pt \
  --output /tmp/update_geometry_audit_seed18_50.json \
  --device cuda \
  --max-batches 50
```
