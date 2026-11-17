# Horizon-wise proposal audit

This train-only audit asks whether the first-order Adam-space proposal blend's
effect is concentrated by forecast horizon. It evaluates the baseline and the
selected bounded proposal on 50 batches from the proposal-blend checkpoints at
seeds `18` and `67`. It is a diagnostic, not a validation result, and it does
not open the test split.

The machine-readable summary is
[`HORIZON_PROPOSAL_AUDIT.json`](HORIZON_PROPOSAL_AUDIT.json).

The table reports mean selected-minus-baseline per-horizon MSE change, grouped
into early (horizons 1–16), middle (17–33), and late (34–50). Negative values
mean that the selected proposal reduces the batch error.

| seed | reference | early | middle | late | all horizons |
| ---: | --- | ---: | ---: | ---: | ---: |
| 18 | Hydrostatic | -0.000333 | -0.000160 | -0.000069 | -0.000184 |
| 18 | MUSCL-HR | -0.000067 | +0.000123 | +0.000158 | +0.000074 |
| 18 | Boussinesq | +0.000254 | +0.000201 | +0.000177 | +0.000210 |
| 67 | Hydrostatic | +0.000053 | +0.000044 | +0.000021 | +0.000039 |
| 67 | MUSCL-HR | -0.000096 | -0.000104 | -0.000073 | -0.000091 |
| 67 | Boussinesq | +0.000019 | +0.000181 | +0.000163 | +0.000123 |

The same pattern appears in both audited seeds: Boussinesq error increases on
average, with the largest increase after the early horizons. This suggests a
possible next hypothesis, such as a horizon-aware or per-reference protection
constraint. It does not justify implementing that constraint yet because this
audit uses training batches and would need a preregistered comparison against
the current proposal blend and a loss-only robust control.
