# Horizon-aware proposal smoke result

The opt-in horizon-aware finite-step policy completed a one-epoch,
10-batch train/validation smoke on seed `18` without non-finite losses or
parameter-restore failures.

| condition | worst-reference validation relative `L2` |
| --- | ---: |
| equal AdamW baseline | 0.997440 |
| horizon-aware proposal | 0.997485 |

The difference is `+0.000045` for the candidate. This is a smoke result, not a
method evaluation, but it provides no early viability signal. The planned
50-batch, three-seed campaign is therefore not started. Keep the implementation
opt-in and require the protocol in
[`HORIZON_AWARE_PROPOSAL_PLAN.md`](HORIZON_AWARE_PROPOSAL_PLAN.md) before any
larger run.
