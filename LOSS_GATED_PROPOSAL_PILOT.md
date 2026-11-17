# Reference-loss-gated proposal pilot

This pilot tests one narrow hypothesis: the Adam-space proposal blend should
activate only when the per-reference training-loss ratio is at most `1.25`.
The gate is reference-specific and leaves the existing proposal comparator
unchanged when disabled. It uses the parent-row protocol, seed `18`, four
epochs, and ten train batches. The final-test pool remains closed.

The command was:

```bash
.venv/bin/python scripts/run_update_alignment_pilot.py \
  --config configs/experiment/reference_loss_gated_proposal_parent_pilot.yaml \
  --condition loss_gated_proposal \
  --seed 18 \
  --device cuda
```

| Condition | Best epoch | Worst-reference rel-$L_2$ | Mean-reference rel-$L_2$ | Global rel-$L_2$ | Train seconds/epoch |
| --- | ---: | ---: | ---: | ---: | ---: |
| Matched baseline | 4 | 0.983222 | 0.979139 | 0.978648 | 2.25 |
| Loss-gated proposal | 4 | 0.983234 | 0.979156 | 0.978666 | 6.36 |

The gate activated on about `10%` of batches. The candidate was slightly worse
on all three validation summaries and cost about `2.8x` the baseline train
time. This short seed-18 result is negative and does not justify a full
confirmation or a fresh-test run. The machine-readable record is
[`LOSS_GATED_PROPOSAL_PILOT.json`](LOSS_GATED_PROPOSAL_PILOT.json).
