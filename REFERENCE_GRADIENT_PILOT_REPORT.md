# Gated reference-gradient pilot report

Date: 2026-11-08

This short parent-data pilot compared equal-reference AdamW with the gated
reference-gradient update. It used the conditioned FNO, the same horizon-
weighted MSE, four epochs, ten train batches per epoch, the same checkpoint
metric, and seeds `18`, `36`, and `67`. Only the parent train and validation
splits were read. The reserved fresh-test pool was not opened.

## Validation result

| seed | condition | worst-reference rel L2 | mean-reference rel L2 | overall rel L2 |
| ---: | --- | ---: | ---: | ---: |
| 18 | equal AdamW | 0.985374 | 0.981395 | 0.980889 |
| 18 | gated balancing | 0.984876 | 0.981201 | 0.980768 |
| 36 | equal AdamW | 0.982665 | 0.978600 | 0.978104 |
| 36 | gated balancing | 0.982036 | 0.978179 | 0.977742 |
| 67 | equal AdamW | 0.984647 | 0.980836 | 0.980375 |
| 67 | gated balancing | 0.983968 | 0.980455 | 0.980073 |

The paired candidate-minus-baseline deltas were:

```text
seed 18: worst -0.000497, mean -0.000194, overall -0.000121
seed 36: worst -0.000628, mean -0.000420, overall -0.000363
seed 67: worst -0.000679, mean -0.000381, overall -0.000302
```

The candidate improved all three reported validation summaries for all three
seeds in this short screen. The average worst-reference improvement was
`-0.000602`, and the average mean-reference improvement was `-0.000332`.

## Update diagnostics and cost

The gate activated on approximately `60%`–`100%` of batches by epoch. The
reference norm ratio stayed around `1.6`–`2.1`, consistent with the pre-pilot
gradient audit. The candidate reduced the Boussinesq update weight below one;
the final-epoch weights were approximately:

```text
seed 18: [1.156, 1.136, 0.708]
seed 36: [1.109, 1.095, 0.796]
seed 67: [1.112, 1.105, 0.783]
```

The candidate used three backward passes per training batch instead of one.
Measured training wall time was about `1.13`–`1.21` times the baseline across
the three seeds, with an average ratio of `1.17`. This is a material but bounded
cost for the short pilot.

## Decision

The branch passes the short viability screen: all three seeds improve the
predeclared worst-reference metric without a mean or overall regression. This
does not establish a final method claim because the budget is deliberately
short. The next gate is a full matched train/validation confirmation using the
same three seeds, checkpoint rule, and resource accounting. Keep the fresh test
closed until that confirmation and the analysis are frozen.

Machine-readable outputs are under the ignored
`experiments/reference_gradient_parent_pilot/` directory.
