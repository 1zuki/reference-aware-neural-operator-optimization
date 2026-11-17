# Loss-only robust-control pilot

This is a short, train/validation-only control run for the named
`worst_reference` loss. It uses the same parent-row protocol, architecture,
seed, four-epoch horizon, and ten train batches as the existing Pareto pilot
rows. The reserved final-test pool was not accessed.

The run command was:

```bash
.venv/bin/python scripts/train.py \
  --config configs/experiment/worst_reference_parent_pilot.yaml \
  --device cuda
```

The first run spent about seven minutes loading the 21 GB shard set because the
pilot config initially did not point at the existing fast cache; GPU utilization
was near zero during that phase. The config now reuses the existing
`experiments/reference_gradient_parent_confirmation/fast_cache` for future
runs. The completed run used four epochs and ten optimizer steps per epoch.

| Condition | Best epoch | Worst-reference rel-$L_2$ | Mean-reference rel-$L_2$ | Global rel-$L_2$ |
| --- | ---: | ---: | ---: | ---: |
| Pareto $α=1.0$ | 4 | 0.985374 | 0.981395 | 0.980889 |
| Pareto $α=0.75$ | 4 | 0.986215 | 0.981820 | 0.981212 |
| Pareto $α=0.5$ | 4 | 0.987166 | 0.982399 | 0.981700 |
| `worst_reference` | 3 | 0.989081 | 0.985313 | 0.984779 |

On this one seed and short horizon, the loss-only robust control is worse than
all three matched Pareto rows. This is an exploratory negative result, not a
confirmation, optimizer claim, or final-test result. The machine-readable
record is [`LOSS_ONLY_ROBUST_CONTROL_PILOT.json`](LOSS_ONLY_ROBUST_CONTROL_PILOT.json).
