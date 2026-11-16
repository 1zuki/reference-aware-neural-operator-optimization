# Parent-row reference-gradient report

Date: 2026-11-16

This is the corrected train/validation-only screen for the gated
reference-gradient candidate. It uses the parent-compatible independent-row
sampler, 30,000 training rows, 476 optimizer steps per epoch, batch size 63,
21 rows per solver, persistent workers, and seeds 18, 36, and 67. The equal
AdamW null is the completed `parent_row_parity_pilot` using the same protocol.
The reserved test split was not opened.

| Seed | Null worst rel L2 | Candidate worst rel L2 | Candidate minus null | Null global rel L2 | Candidate global rel L2 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 18 | 0.342430 | 0.340980 | -0.001450 | 0.319211 | 0.318679 |
| 36 | 0.343853 | 0.345422 | +0.001569 | 0.320533 | 0.321974 |
| 67 | 0.341424 | 0.342350 | +0.000926 | 0.317587 | 0.317781 |

The candidate improves the predeclared worst-reference metric for only one of
three seeds. The mean paired change is +0.000348 relative L2, so the aggregate
direction is a small regression. The global and mean-reference metrics show the
same pattern: seed 18 improves, while seeds 36 and 67 regress.

The candidate performs 1,428 backward passes per epoch instead of 476. Its
training wall time was 1.45x to 1.69x the null across the three seeds. The
additional cost is therefore not justified by a reliable accuracy gain.

## Decision

The gated reference-gradient branch fails its corrected improvement gate. Do
not run the expensive full confirmation. Keep the implementation and its
diagnostics as a reproducible comparator, and use equal AdamW with the
parent-compatible row sampler as the supported baseline for the next work.
