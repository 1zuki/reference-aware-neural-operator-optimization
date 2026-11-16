# Reference-Pareto pilot report

Date: 2026-11-08

The short parent-data pilot compared equal scalarization with two bounded
mean/worst-reference preferences. Every run used the conditioned FNO,
train/validation data only, seed-specific deterministic setup, four epochs,
ten train batches per epoch, the same AdamW settings, and checkpoint selection
by worst-reference relative `L2`. The reserved test split was not opened.

| alpha | mean worst-reference relative `L2` | paired worst-reference deltas vs alpha=1 |
| ---: | ---: | --- |
| 1.00 | 0.984229 | baseline |
| 0.75 | 0.985256 | +0.000841, +0.000949, +0.001291 |
| 0.50 | 0.986467 | +0.001792, +0.002037, +0.002886 |

The equal scalarization baseline wins on the worst-reference metric for all
three seeds. It also has the lowest mean-reference relative `L2` average:
`0.980277` versus `0.980865` for `alpha=0.75` and `0.981644` for `alpha=0.5`.

This is a short pilot, so it does not support a final method claim. It does
show that the current Pareto preference set is not viable as an improvement
under the tested budget. The project should retain the implementation as a
transparent optimizer comparison, stop preference expansion, and report the
null unless a separately justified objective or budget changes the question.

Machine-readable outputs are under the ignored
`experiments/pareto_parent_pilot/` directory.
