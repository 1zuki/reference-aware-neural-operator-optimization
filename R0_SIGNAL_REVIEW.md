# R0 signal review

Date: 2026-11-08

The full R0 run used the completed conditioned seed-18 baseline checkpoint
(`experiments/gate_a/conditioned_equal_updates/seed_18/best.pt`) and the external
parent train/validation pools. It streamed all 10,000 train and 1,000 validation
scenarios on the GPU. The reserved test split was not opened.

The audited rerun fit disagreement risk cutpoints on train and applied them to
validation. The runner also verified that the checkpoint's saved model/data
contract matched the requested R0 configuration.

The primary signal was relative matched-reference disagreement. The control
model predicted baseline per-reference, per-horizon RMSE from target energy,
source amplitude, source spatial variance, horizon, reference identity, and
single-reference target difficulty. The augmented model added disagreement.

| result | value |
| --- | ---: |
| control validation RMSE | 0.158581806 |
| disagreement validation RMSE | 0.158582166 |
| augmented minus control | +0.000000360 |
| grouped scenario bootstrap 95% interval | [-0.000375107, 0.000417930] |
| stratified shuffled disagreement delta | +0.000000457 |
| risk-stratification slope | -0.141448661 |
| risk-stratification monotonic | false |

R0 **fails**. Disagreement does not provide supported out-of-sample predictive
value or a stable stratified risk pattern beyond the declared controls. The
small true-versus-shuffled difference is not evidence of a useful signal.

The DCRP method branch stops here. Keep the conditioned AdamW model as the
baseline study and report this null result. Do not run R1 allocation training
or open the reserved final-test pool.

The machine-readable report is the ignored artifact at
`experiments/r0_signal/conditioned_seed18_full/report.json`.
