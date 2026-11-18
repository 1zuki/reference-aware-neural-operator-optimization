# Project status and claim boundary

This file is the short handoff for the current research state. It separates
implemented behavior, observed evidence, and claims that remain unsupported.

## Supported training path

The supported baseline is the parent-compatible row protocol:

```text
matched solver rows -> 21 rows per solver in each batch -> equal AdamW
```

The current strongest experimental comparator is the opt-in
`WorstReferenceProposalBlend`. It reconstructs per-reference AdamW proposals,
tests bounded blends against the equal AdamW proposal, and selects a blend only
when the normalized worst first-order reference change improves.

## Evidence matrix

| Question | Evidence | Current interpretation |
| --- | --- | --- |
| Does raw reference-gradient conflict justify the method? | AdamW transforms raw geometry. Applied proposals are positively aligned even when raw gradients are not. | Raw-gradient surgery is not the main novelty path. |
| Does the first-order proposal blend help? | Full confirmation improves worst-reference relative `L2` on seeds 18 and 36, with a small seed-67 regression. The preregistered three-seed replication improves all three seeds, but its paired interval includes zero. | Strongest comparator, exploratory result. |
| Does the first-order score predict a finite update? | Across 50 train batches for seeds 18, 36, and 67, correlation is `0.984–0.999`. Hydrostatic has the weakest sign agreement. | Useful local diagnostic, not a validation guarantee. |
| Does exact finite-step candidate selection replace the first-order gate? | Corrected three-seed screen improves over equal AdamW on all seeds, but beats the first-order blend only on seed 36 and costs about five times the forward-pass accounting. | Keep as opt-in comparator. Do not promote. |
| Has a new universal optimizer contribution been established? | No. All intervals that matter for the proposal-blend claim still cross zero, and the benchmark is a single tsunami surrogate. | Claim remains unsupported. |
| Is there a loss-only robust control? | The named `worst_reference` loss computes a smooth maximum over per-reference base losses and is unit-tested. A short seed-18 pilot is worse than the matched Pareto rows. | Control is implemented; the exploratory negative result does not support a method claim. |
| Is there an optimizer-metric control? | The existing post-Adam update-alignment comparator covers the control role; its full confirmation is mixed and overlaps GUA/MAdam-style prior art. | Do not add a generic MAdam clone; any novelty must be reference-specific. |
| Does a reference-loss gate rescue the proposal blend? | A fixed `1.25` loss-ratio gate activated on 10% of seed-18 pilot batches, was slightly worse on all validation summaries, and cost about 2.8x wall time. | Negative short pilot; do not promote or confirm. |
| Has the fresh final test been evaluated? | No. The external generation was intentionally paused after 20 complete three-reference scenarios. | Fresh-test claim remains closed. |

## Frozen boundaries

- The parent `tsunami-surrogate` checkout is separate and may contain dirty user
  work. This repository does not overwrite it.
- The existing parent test split remains prior-test evidence.
- The fresh final-test split remains closed until the protocol, analysis, and
  checkpoint choices are explicitly frozen.
- The partial external generation is resumable, but it is not evaluation data.

## Reproducible evidence

- Proposal-blend results: [`REFERENCE_PROPOSAL_BLEND_REPORT.md`](REFERENCE_PROPOSAL_BLEND_REPORT.md)
- Finite-step geometry audit: [`UPDATE_GEOMETRY_FINITE_STEP_AUDIT.md`](UPDATE_GEOMETRY_FINITE_STEP_AUDIT.md)
- Corrected exact-gate screen: [`FINITE_STEP_PROPOSAL_CORRECTED_SCREEN.md`](FINITE_STEP_PROPOSAL_CORRECTED_SCREEN.md)
- Preregistered paired comparison: [`PREREGISTERED_PROPOSAL_BLEND_COMPARISON.json`](PREREGISTERED_PROPOSAL_BLEND_COMPARISON.json)
- Horizon-wise proposal diagnostic: [`HORIZON_PROPOSAL_AUDIT.md`](HORIZON_PROPOSAL_AUDIT.md)
- Horizon-aware follow-up plan: [`HORIZON_AWARE_PROPOSAL_PLAN.md`](HORIZON_AWARE_PROPOSAL_PLAN.md)
- Novelty boundary: [`NOVELTY_BOUNDARY.md`](NOVELTY_BOUNDARY.md)
- Horizon-aware smoke result: [`HORIZON_AWARE_PROPOSAL_SMOKE.md`](HORIZON_AWARE_PROPOSAL_SMOKE.md)
- Decision log: [`PROJECT_DECISION_AND_ROADMAP.md`](PROJECT_DECISION_AND_ROADMAP.md)
- Fresh-test state: [`FINAL_TEST_PREFLIGHT.md`](FINAL_TEST_PREFLIGHT.md)
- Pair-ablation plan: [`REFERENCE_PAIR_ABLATION_PLAN.md`](REFERENCE_PAIR_ABLATION_PLAN.md)

The next scientifically meaningful action is a protocol decision, not another
unregistered optimizer sweep: either freeze the proposal blend as the course
comparator and write the limitations clearly, or preregister a new hypothesis
that changes the update information or the training allocation mechanism. The
horizon audit gives one concrete candidate hypothesis, namely protecting the
late-horizon Boussinesq objective, but it is not yet a method result.

| Does the reference-conditional trust-region rule pass a mechanism sanity test? | On five fixed conflicting anisotropic quadratics, it improved worst loss on 2/5 seeds and regressed on 3/5; all trajectories were finite. | Synthetic gate failed; do not integrate or run the parent pilot. |
| Does removing Hydrostatic change the reference objective in a controlled sensitivity case? | The MUSCL-HR/Boussinesq pair setup passed matched-roster, input-identity, and balanced-batch checks. A four-epoch baseline pilot completed on seeds 18, 36, and 67; Boussinesq was worst on all three seeds. | Keep Hydrostatic in the primary benchmark; retain the pair as a secondary sensitivity baseline. |
