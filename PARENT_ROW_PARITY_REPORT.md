# Parent-row parity report

Date: 2026-11-16

This pilot checks whether the current training runner can reproduce the parent
training protocol before comparing optimizers. It uses the conditioned pooled
train and validation roots, the full 30,000-row train split, 476 optimizer
steps per epoch, batch size 63, and 21 independent rows from each of the three
solvers per batch. The reserved test split was not opened.

The row lane strips the pooled solver-ID channel, passes the physical inputs to
the current solver-conditioned FNO, and supplies the solver index separately.
Validation reports both the parent-style global `val_rel_l2` and the complete
per-reference vector. The loader uses the persistent fast cache, and the
sampler reads solver labels from metadata without materializing every tensor.

| Seed | Epoch 1 global rel L2 | Epoch 4 global rel L2 | Epoch 4 worst-reference rel L2 | Train seconds/epoch |
| ---: | ---: | ---: | ---: | ---: |
| 18 | 0.405319 | 0.319211 | 0.342430 | 142.7 |
| 36 | 0.405304 | 0.320533 | 0.343853 | 162.0 |
| 67 | 0.412903 | 0.317587 | 0.341424 | 146.2 |

The corresponding matched-scenario fair baseline had epoch-4 worst-reference
relative L2 values of 0.351042, 0.350205, and 0.355658. The parent training
matrix reported global epoch-4 relative L2 values of 0.310898, 0.314439, and
0.307889. The row lane therefore follows the parent trajectory much more
closely than the matched-scenario lane, while still retaining the current
runner's per-reference diagnostics.

This is a protocol result, not an optimizer win. The next optimizer comparison
must use this parent-compatible row lane for both the equal-AdamW null and the
candidate. A candidate that only wins in the matched-scenario lane is not
interpretable as an optimizer improvement.
