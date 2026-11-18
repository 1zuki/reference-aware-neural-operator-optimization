# Optimizer research exit report

## Decision

The current optimizer-invention branch is closed. The repository contains a
reproducible, parent-compatible benchmark and several carefully controlled
optimizer comparators, but the evidence does not support a confirmed novel
optimizer contribution. The project should be written as an evidence-gated
reference-aware benchmark and null/mixed optimizer study unless a future
branch changes the benchmark, observable, or available compute.

## Evidence boundary

| Branch | Result | Decision |
| --- | --- | --- |
| Gate A sharing controls | Conditioned training did not show a supported sharing-cost difference. | Keep the conditioned AdamW model as the baseline. |
| R0 disagreement signal | Disagreement added no supported predictive value. | Close disagreement-allocation branch. |
| Pareto scalarization | Short pilots favored the equal scalarization row over tested compromises. | Keep as historical comparator. |
| Spectral weighting | Slightly worse than the horizon-weighted baseline across the three pilot seeds. | Close spectral preference branch. |
| Post-Adam alignment | Mixed full confirmation; paired intervals include zero; 1.47x–2.00x cost. | Applied-update control only. |
| Adam-space proposal blend | Strongest comparator, but preregistered interval includes zero; seed-level behavior is mixed. | Exploratory comparator only. |
| Exact finite-step proposal | Improves baseline in the corrected screen but beats first-order blending on only one seed and costs substantially more. | Opt-in diagnostic only. |
| Loss-only `worst_reference` | Negative seed-18 pilot against matched Pareto rows. | Do not promote. |
| Reference-loss-gated proposal | Negative seed-18 pilot; ~10% gate activation and ~2.8x cost. | Do not promote or confirm. |
| Generic optimizer-metric correction | MAdam/GUA establish the prior-art boundary; existing post-Adam alignment already serves as a control. | Do not clone a generic method. |

All experiments above use train/validation data. The reserved fresh-test split
remains closed, and the partial external generation is not evaluation evidence.

## What is defensible

The defensible contribution is a controlled study of how numerical-reference
choice, solver conditioning, and optimizer-space proposal rules affect a
solver-conditioned tsunami neural operator. The work contributes explicit data
lineage, parent-compatible sampling, per-reference and horizon diagnostics,
matched update accounting, and transparent negative results.

Do not claim a universal optimizer, a first reference-aware optimizer, or a
confirmed improvement over AdamW. A future method claim requires a new
hypothesis, a predeclared control matrix, independent validation evidence, and
only then a one-time fresh-test evaluation.

The machine-readable records for the latest controls are
`LOSS_ONLY_ROBUST_CONTROL_PILOT.json` and
`LOSS_GATED_PROPOSAL_PILOT.json`. The broader evidence remains linked from
`PROJECT_STATUS.md` and `PROJECT_DECISION_AND_ROADMAP.md`.

The proposed reference-conditional trust-region rule also failed its synthetic
quadratic gate: 2/5 worst-objective improvements and 3/5 regressions under the
fixed protocol. It was not integrated into the real training engine, and no
parent pilot was run.
