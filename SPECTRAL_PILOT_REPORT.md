# Spectral-weighting pilot report

Date: 2026-11-08

The pilot compared the existing horizon-weighted MSE baseline with bounded
radial Fourier weighting (`spectral_power=2`, `spectral_max_weight=4`) on the
parent train/validation pools. It used the same conditioned FNO, AdamW setup,
four epochs, ten train batches per epoch, checkpoint metric, and seeds `18`,
`36`, and `67`. The reserved test split was not opened.

| condition | mean worst-reference relative `L2` | mean-reference relative `L2` |
| --- | ---: | ---: |
| horizon-weighted baseline | 0.984229 | 0.980277 |
| spectral-weighted | 0.984526 | 0.980566 |

Paired spectral-minus-baseline worst-reference deltas were:

```text
seed 18: +0.000110
seed 36: +0.000462
seed 67: +0.000320
```

The frequency audit on the bounded baseline prediction bundle found that the
highest radial band contained only `2.82e-5` of train residual energy and
`5.82e-6` of validation residual energy. Those fractions were larger than the
corresponding target fractions, but the absolute residual energy was very
small. The pilot provides no evidence that high-frequency error is the main
failure mode.

The spectral branch therefore fails its pilot improvement gate. Keep the
frequency-weighted loss and audit as reproducible comparator infrastructure,
but stop method expansion unless a new diagnostic identifies a different
frequency or temporal failure. The conditioned AdamW baseline remains the
strongest current result. Do not open the fresh test pool.

Machine-readable outputs are under the ignored
`experiments/spectral_parent_pilot/` directory.
