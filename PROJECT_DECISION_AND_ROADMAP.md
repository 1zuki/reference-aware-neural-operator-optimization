# Project Decision and Roadmap

## Current decision — 2026-11-18

The final direction is a reference-aware evaluation paper and course report,
not a new optimizer claim. The canonical plan is
[`PLAN.md`](PLAN.md). Existing optimizer runs remain controlled comparators;
the failed trust-region gate is not promoted or rerun. The MUSCL-HR/Boussinesq
pilot is a secondary sensitivity baseline, while Hydrostatic remains in the
primary three-reference benchmark and the fresh-test pool remains closed until
the analysis is frozen.

The next deliverable is an aggregate evidence table plus four paper figures:
benchmark geometry, model-contract comparison, optimizer audit, and pair/failure
sensitivity. No new optimizer training is currently justified.

## 1. Locked decision

This project is now focused on a reproducible, parent-compatible baseline for
solver-conditioned tsunami neural operators. Equal-reference AdamW with
independent solver-row batching is the supported training path. The gated
reference-gradient update remains a measured comparator, but its corrected
three-seed screen did not justify a full confirmation.

## 2. Project identity

- **Repository name:** `reference-aware-neural-operator-optimization`
- **Repository description:** Evidence-gated, parent-compatible optimization experiments for solver-conditioned tsunami neural operators with numerical references.
- **Working paper title:** **Reference-Aware Evaluation and Optimizer Diagnostics for Solver-Conditioned Tsunami Neural Operators**
- **Supported baseline:** equal-reference horizon-weighted MSE with AdamW and balanced independent solver rows.
- **Historical comparator:** bounded inverse-gradient reference balancing with an AdamW base optimizer.
- **Experimental comparator:** bounded post-Adam reference update alignment. Its
  full confirmation is mixed and does not support a method claim.

The title states the method and application while avoiding a universal-optimizer claim.

## 3. Evidence carried forward from Gate A

The train/validation-only suite contains 12 final-ready runs across seeds `18`, `36`, and `67`. The conditioned model is currently best on the aggregate mean and worst-reference validation metrics; independent training is slightly better on one reference and worse on the other two. All three paired seed differences favor conditioning, but the 95% intervals include zero. Conditioned shared-parameter cosines were positive and directed probes were non-harmful.

This evidence supports a controlled optimizer study. A baseline gradient probe
on the conditioned checkpoints found repeatable reference-level norm imbalance
and occasional near-zero alignment. The reserved final-test pool remains
closed.

## 4. Scientific setting and hypothesis

The parent benchmark supplies matched scenarios evaluated by Hydrostatic, MUSCL-HR, and a weakly dispersive Boussinesq-type numerical reference. The local model is:

```text
f_theta(x, r) -> y_r
```

For each reference `r`, let `E_r(theta)` be the validation error. The objective vector is:

```text
E(theta) = [E_H(theta), E_M(theta), E_B(theta)]
```

The historical comparator pathways were:

```text
matched reference disagreement
        -> bounded scenario/reference risk allocation
        -> mean-versus-worst-reference Pareto trade-off
        -> bounded frequency weighting
        -> gated reference-gradient balancing
```

The supported pathway is:

```text
pooled parent rows
        -> balanced independent solver batches
        -> equal-reference AdamW baseline
        -> per-reference and worst-reference validation diagnostics
```

Disagreement is a model-form signal. It is not physical truth, measurement noise, or evidence that one reference is correct.

## 5. Decision gates

### Gate A: benchmark and sharing context

Complete the fixed architecture, data-lineage, train/validation, sharing-control, and resource protocol. Gate A is complete for the current snapshot. It did not establish a sharing-cost problem.

### Gate R0: information in disagreement (closed)

Using train/validation data only, test whether matched disagreement predicts per-scenario or per-horizon error after controlling for target energy, source amplitude, spatial variance, horizon, and baseline difficulty. Compare true matched disagreement with a stratified shuffle.

The full R0 gate failed. This closes the disagreement-conditioned branch and
retains its null result as project evidence.

### Gate S0: spectral audit (historical, closed)

Audit residual and target energy by radial Fourier band on train/validation
baseline predictions. Continue only if a specific spectral failure is visible.

S0 implementation and synthetic smoke validation are complete. The bounded
parent audit found only a tiny absolute high-frequency residual share.

The S1 three-seed pilot is also complete. Spectral weighting was slightly
worse than the horizon-weighted baseline on mean and worst-reference relative
`L2` for every seed; see `SPECTRAL_PILOT_REPORT.md`. The branch is stopped
unless a new diagnostic identifies a different frequency or temporal failure.

### Gate S1: low-compute spectral pilot (historical, closed)

Compare horizon-weighted MSE with bounded spectral weighting under equal
architecture, seeds, AdamW settings, checkpoint rules, and update budgets.

### Gate S2: confirmation (historical, closed)

Freeze the spectral parameters and analysis, then confirm across seeds `18`,
`36`, and `67`. Keep the reserved test pool closed.

The short three-seed pilot is complete. Equal scalarization was better than
`alpha=0.75` and `alpha=0.5` on both mean and worst-reference relative `L2`.
See `PARETO_PILOT_REPORT.md`; no longer preference sweep is justified without
a new hypothesis.

### Gate G0: gradient-geometry audit

Measure per-reference gradient norms, pairwise direction, normalized alignment,
and the proposed gate rate on train/validation baseline checkpoints. Continue
only if a repeatable imbalance or low-alignment pattern is present.

### Gate G1: gated reference-gradient pilot

Closed. The corrected parent-row screen is recorded in
`REFERENCE_GRADIENT_PARENT_ROW_REPORT.md`. The candidate improved only one of
three seeds and cost 1.45x to 1.69x the null.

### Gate G2: confirmation

Closed. The G1 screen did not pass the two-of-three improvement gate, so no
full confirmation is justified.

### Gate G3: fresh test

Open the reserved fresh-test pool once after the preference, metric, checkpoint
rule, and analysis are frozen. Do not tune from final-test results.

## 6. Candidate update

The candidate keeps the equal-reference horizon-weighted MSE objective. For
each matched batch it computes per-reference gradients, derives bounded
inverse-norm weights, smooths them, and activates them only when the norm ratio
or normalized alignment threshold is crossed. The combined gradient is passed
to AdamW. When the gate is closed, the update is exactly the baseline mean
gradient.

## 7. Baselines and controls

1. Conditioned + horizon-weighted MSE.
2. Conditioned + gated reference-gradient balancing.
3. Shared trunk/reference heads and independent models as capacity and sharing controls.
4. Conditioned + spectral-weighted MSE and Pareto scalarization as historical comparators.

Every comparison matches architecture, data, update count, checkpoint rule, seeds, and either compute or wall-clock budget. Report effective sample counts, memory, and runtime.

## 8. Prior-art boundary

Pareto multi-task learning, Group/L-DRO, dynamic loss weighting, active PDE data allocation, multi-fidelity operator learning, and compute-aware neural-operator training are established. The 2026 refresh in `references-note/` adds Morephy-Net, a non-trivial-fidelity neural-operator benchmark, Operator Boosting, and MLMC training.

The defensible claim is narrower: a bounded reference-gradient update may
improve this solver-conditioned tsunami benchmark if the measured gradient
imbalance is actionable and the matched-budget pilot supports it.

## 9. Evaluation contract

Report the full per-reference error vector, mean and worst-reference error, horizon curves, disagreement-quantile error, supported tsunami diagnostics, effective sample counts, weight/floor behavior, wall time, peak memory, parameter and optimizer-state cost, seed-level uncertainty, and exact data/config/checkpoint lineage.

Keep numerical-reference discrepancy separate from physical validation. Calibration or coverage claims require an explicit uncertainty object and coverage measurement.

## 10. DS106 core and fallback

The DS106 core is one fixed tsunami neural-operator architecture, Gates A and
G0–G2, a small optimizer comparison, and a three-seed confirmation when
compute allows. If the method gates fail, the deliverable is a rigorous null or
diagnostic study rather than a forced optimizer claim.

Fallbacks:

- R0/Pareto fails: retain both null comparisons;
- G0 fails: retain the conditioned baseline and report no actionable gradient imbalance;
- G1/G2 fails: report the reference-gradient comparison with uncertainty and resource trade-offs;
- S3 fails: report the train/validation study with no final-test claim;
- all gates pass: an FAO method paper or thesis continuation becomes justified.

## 11. Execution order

1. Preserve Gate A artifacts and benchmark contract.
2. Retain the failed R0, Pareto, spectral, and gradient-balancing branches as historical nulls.
3. Use the parent-compatible row sampler and equal AdamW as the supported baseline.
4. Keep the reserved fresh-test pool closed until a new hypothesis and protocol are approved.
5. Write the project result around the corrected protocol and its limitations.

## 12. Deferred extensions

Post-Adam projection or state alignment, learned routing, mixture-of-experts,
physics-informed losses, multiple backbones, a second PDE system, theory of
disagreement-to-risk calibration, and journal-scale replication remain
continuation options.

## 13. Provenance and source files

- [`sources/a.md`](sources/a.md) and [`sources/b.md`](sources/b.md) are temporary-chat critiques preserved as planning inputs.
- [`sources/shared_chatgpt_response.md`](sources/shared_chatgpt_response.md) archives the later shared discussion.
- [`sources/shared_chatgpt_response_earlier.md`](sources/shared_chatgpt_response_earlier.md) archives the earlier shared discussion.
- [`REFERENCE_GRADIENT_PLAN.md`](REFERENCE_GRADIENT_PLAN.md) contains the historical comparator update, pilot gate, and stop conditions. [`SPECTRAL_PLAN.md`](SPECTRAL_PLAN.md), [`PARETO_SCALARIZATION_PLAN.md`](PARETO_SCALARIZATION_PLAN.md), and [`PLAN.md`](PLAN.md) are superseded records.
- The parent benchmark is the ignored `tsunami-surrogate/` checkout; this repository does not copy its private data, checkpoints, or credentials. Required loader/utilities and pooled-reference configuration snapshots remain vendored locally with provenance, while runtime parent imports use the `tsunami_surrogate` namespace.
- Literature and venue claims from shared chats are historical until verified against primary sources.

### 2026-11-08: gated reference-gradient branch

- [x] Audited the parent-paper motivation: solver conditioning improves each
  requested target and gives the largest relative gain to Boussinesq.
- [x] Measured a repeatable reference-gradient norm imbalance on conditioned
  baseline checkpoints; maximum-to-minimum ratios were `1.73`, `1.94`, and
  `1.90` for seeds `18`, `36`, and `67`.
- [x] Added bounded gated reference-gradient balancing on top of AdamW, with
  checkpointed state and per-step gradient diagnostics.
- [x] Added synthetic unit and smoke coverage.
- [x] Completed the short matched parent train/validation pilot; gated
  balancing improved worst-reference, mean-reference, and overall validation
  relative `L2` for all three seeds, with approximately `1.17x` mean training
  wall-time cost.
- [x] Closed the corrected parent-row candidate screen without a full-budget
  confirmation because the two-of-three improvement gate failed.

### 2026-11-16: parent-compatible baseline and candidate audit

- [x] Added independent pooled-row batching with 21 rows per solver and 476
  optimizer steps per epoch, matching the parent training matrix.
- [x] Fixed row-evaluation accumulation so solver-ordered validation batches
  retain all three reference metrics.
- [x] Completed the three-seed four-epoch equal-AdamW parity pilot; the results
  are recorded in `PARENT_ROW_PARITY_REPORT.md`.
- [x] Completed the corrected gated reference-gradient screen; it improved only
  one seed, cost 1.45x to 1.69x the null, and is closed without full confirmation.
- [x] Kept the reserved final-test pool closed.

### 2026-11-16: AdamW update-geometry audit

- [x] Added a non-mutating reconstruction of the next AdamW proposal from a
  saved optimizer state, including complex Fourier parameters.
- [x] Audited two balanced train batches at the end of the parent-row baseline
  for seeds `18`, `36`, and `67`.
- [x] Confirmed raw norm ratios of `2.88` to `3.80`, occasional negative raw
  pairwise cosines, and positive AdamW-proposal pairwise cosines of `0.568` to
  `0.705`.
- [x] Confirmed that the equal-reference baseline update had a negative
  first-order loss change for every reference in the audited batches.
- [x] Sample 50 train batches per seed and run the finite-step loss check. The
  first-order proposal score tracks exact finite AdamW loss changes closely
  for MUSCL-HR and Boussinesq, while Hydrostatic remains a measurable failure
  mode. See `UPDATE_GEOMETRY_FINITE_STEP_AUDIT.md` and its JSON summary.

The detailed evidence is in
[`UPDATE_GEOMETRY_AUDIT.md`](UPDATE_GEOMETRY_AUDIT.md). This result closes the
pre-Adam geometry as the primary intervention point. It does not establish a
validation improvement or open the reserved test pool.

The 50-batch exploratory screen for the post-Adam policy improved all three
seeds on mean and worst-reference validation relative `L2`, with small paired
deltas and a 2.0x to 2.4x wall-time cost. The result is recorded in
[`REFERENCE_UPDATE_ALIGNMENT_PILOT_REPORT.md`](REFERENCE_UPDATE_ALIGNMENT_PILOT_REPORT.md).
The fair four-epoch, 476-batch confirmation improved worst-reference relative
`L2` on two of three seeds and mean-reference relative `L2` on all three, but
both paired intervals include zero and the candidate costs 1.47x to 2.00x wall
time. Keep it as a transparent applied-update comparator. Do not make a method
claim or open the fresh-test pool.

The stronger Adam-space proposal blend then improved worst-reference relative
`L2` on two of three seeds with a paired mean delta of `-0.000960`, while seed
67 regressed by `+0.000415` and the paired interval still included zero. Its
full evidence is in
[`REFERENCE_PROPOSAL_BLEND_REPORT.md`](REFERENCE_PROPOSAL_BLEND_REPORT.md).
This is the strongest comparator in the current repository. The project still
does not have a confirmed optimizer contribution.

The corrected finite-step proposal gate was then screened on the same 50-batch
train/validation protocol. It improved over equal AdamW on all three seeds,
but beat the first-order proposal blend on only seed 36 while requiring five
times the forward-pass accounting and about 1.5x its wall time. Keep it as an
opt-in comparator and do not promote it as the method contribution. Results
are in `FINITE_STEP_PROPOSAL_CORRECTED_SCREEN.md`.

The 25% blend confirmation and the absolute-loss scoring check were also
completed. The 25% blend reduced the seed-67 regression but produced a paired
worst-reference delta of `-0.000296` with an interval crossing zero. Absolute
scoring still regressed on seed 67. These variants are retained as negative
controls in the proposal-blend report.

Two independent replication seeds (`1729`, `2718`) then improved both mean and
worst-reference relative `L2` in the full confirmation. The five-seed pooled
paired interval is narrowly below zero, but the replication was chosen after
the original result and remains exploratory. A preregistered replication is
required before opening the fresh-test pool or claiming a new optimizer.

The next fixed-seed protocol is frozen in
[`PREREGISTERED_PROPOSAL_BLEND_REPLICATION.md`](PREREGISTERED_PROPOSAL_BLEND_REPLICATION.md)
with new seeds `31415`, `271828`, and `65537`.

The preregistered replication completed with all three seeds improving on both
validation summaries. The paired worst-reference delta was `-0.001819` with
`df=2` interval `[-0.004201, 0.000563]`. This supports the candidate as a
serious research direction while leaving the single-benchmark claim
exploratory.

The preregistered horizon audit also shows aggregate improvement for all three
references in all three seeds. Improvements occur on 90.0% of Hydrostatic
horizons, 90.7% of MUSCL-HR horizons, and 84.7% of Boussinesq horizons. The
details are in
[`REFERENCE_PROPOSAL_BLEND_HORIZON_REPORT.md`](REFERENCE_PROPOSAL_BLEND_HORIZON_REPORT.md).

The final-test reservation preflight passes its contract checks. Local storage
and memory are too constrained for a responsible one-time generation. The
exact target requirements and command sequence are recorded in
[`FINAL_TEST_PREFLIGHT.md`](FINAL_TEST_PREFLIGHT.md).

## 14. Implementation status

Status is updated after every implementation slice so the roadmap remains the
source of truth rather than an inferred summary of the working tree.

### 2026-10-03

- [x] Stage 1 synthetic matched-reference diagnostic scaffold: data contract, conditioned FNO, shared-trunk/reference-head and independent controls, AdamW training, diagnostics, smoke scripts, tests, and Ruff validation.
- [x] Runtime boundary: use a self-contained repository; do not import source code, configuration, data, checkpoints, or credentials from an external parent checkout.
- [x] Vendor the parent loader/utilities and pooled-reference configuration snapshots with source commit and copied-file hashes in `vendor_provenance.json`.
- [x] Add and validate the local pooled-shard to matched-reference adapter; anonymous and conditioned source channels are normalized to physical inputs.
- [x] Add parent-contract tests for manifest/hash integrity, roster/pairing, channel mode, balanced sampling, and duplicate/missing scenarios.
- [x] Reconcile the benchmark-specific data lineage and experiment protocol before any real parent-data training run: the frozen contract records the parent commit, common-time lineage and split hashes, normalization lineage, input/target shapes, solver roster, FNO architecture, horizon loss, AdamW schedule, checkpoint rule, seed list, update budgets, and prior-test status.

### 2026-10-08

- [x] Reserve a separate fresh-test namespace and fail-closed generation contract: candidate seed 1729, exact parent generation/preprocess/evaluation config hashes, isolated raw/processed roots, and explicit Gate A/B and baseline-freeze prerequisites. The complete fresh final-test split remains unopened; a partial 20-scenario generation is paused externally and is not evaluation evidence.
- [ ] Generate and independently verify the reserved fresh final-test pool only after all model, baseline, preprocessing, and analysis choices are frozen; until then, treat the existing parent test pool as prior-test evidence only.

### 2026-10-12

- [x] Reconciled the live parent checkout pointer to the namespace-migration commit `fe862751f26d4eeb918e7922c75ddab3831a9b44`; the migration changes imports only, and all bound data/config hashes remain unchanged.
- [x] Added a train/validation-only lazy pooled adapter with scenario pairing, physical-input identity checks, external-shard indexing, shard-local batching, and test-split rejection. No parent data was copied or materialized.
- [x] Added parent-compatible anonymous and solver-ID-conditioned FNO variants, the frozen 48/14/6 architecture configuration, horizon-weighted MSE, and streaming validation metrics; no real-data pilot was run.
- [x] Added cosine scheduler, validation-metric `best.pt`, resumable `checkpoints/last.pt`, patience/min-delta early stopping, and config capture; the lifecycle is covered by a synthetic regression and no real-data pilot was run.
- [x] Completed the train/validation-only Gate A evidence review; the old gradient-conflict probe path is retained only in historical artifacts, not in the active trainer.
- [x] Ran a one-epoch, one-batch train/validation-only integration smoke for anonymous, solver-conditioned, shared-trunk/head, and independent controls against the external parent shards. Checkpoints, validation metrics, and diagnostics were written under `/tmp`; this is an integration check, not Gate A evidence, and the parent test pool was not opened.
- [x] Completed the remaining ordinary-AdamW diagnostic parity; the measured candidate/applied update and resource fields are recorded without changing the training budget between periodic probes.
- [ ] Run the train/validation-only Gate A control protocol before any test access or method claim.

### 2026-10-14

- [x] Added the ignored `tsunami-surrogate/` checkout at the repository root, pinned to parent commit `23864a006d0655192f9e878537502b7cb778c612`.
- [x] Added reproducible bootstrap for the separately cloned parent checkout; parent modules import through the checkout-local `tsunami_surrogate -> src` symlink, while root code uses the `src.parent_surrogate` bridge. Parent data and experiments remain external symlinks and are never staged by this repo.
- [x] Verified 23 tests, Ruff formatting/checks, and parent namespace imports after the migration.

### 2026-10-15

- [x] Completed Stage 1 diagnostic parity for ordinary AdamW: candidate versus applied update norms/cosine/error, optimizer-state and parameter memory, process/GPU peak-memory fields, wall-clock timing, and forward/backward pass accounting plus periodic-probe count/runtime are recorded in run history and `diagnostics.jsonl`.
- [x] Added regression coverage for AdamW update parity and resource logging; the repository now passes 30 tests and Ruff formatting/checks.
- [x] Added a prepare-only Gate A suite manifest and script for the four controls across seeds `18`, `36`, and `67`; it validates external train/val roots, emits 12 ignored configs plus `runs.tsv`, and submits nothing.
- [x] Added a review-first Gate A validator/runner and output summarizer. It rejects test paths and unsafe output locations, requires the explicit `test_access: forbidden` guard, records append-only execution status, and reports per-run/per-control validation and resource summaries. No training was started by this slice.
- [x] Reviewed the prepared Gate A commands and output locations against the live external roots: 12 runs across four controls and seeds `18`, `36`, and `67`, with `10,000` train and `1,000` validation scenarios per root. No training started, no parent test data was opened, and no Gate A result is claimed.
- [ ] Execute the reviewed train/validation-only Gate A run; no parent test data access or method claim is allowed before the evidence review.

### 2026-10-18

- [x] Added a sequential, explicit-`--execute` Gate A runner for the prepared train/validation-only manifest. Review mode resolves every external train and validation dataset and performs no training; execution refuses non-empty run directories and writes status records to the ignored suite directory.
- [x] Added a Gate A summarizer that emits ignored JSON/TSV reports with run completeness, best validation metric, timing, diagnostic counts, and peak memory. It does not inspect or access the parent test pool.
- [x] Added regression tests for test-path rejection, output safety, existing output summarization, and run-list path traversal; focused tests and Ruff pass.
- [x] Started the reviewed `anonymous_seed_18` train/validation-only pilot. It reached epoch 2 with `best.pt`, `checkpoints/last.pt`, and diagnostics intact, then was stopped because local compressed-shard throughput was too low for a responsible 256-epoch laptop run. This is an interrupted pilot, not Gate A evidence.
- [x] Added checkpoint resume support with config-drift guards, append-only diagnostics, epoch-contiguous history recovery, sampler epoch restoration, explicit run status, and a resume regression test. The interrupted pilot is resumable without opening test data or overwriting earlier epochs.
- [ ] Resume the pilot and execute the reviewed Gate A controls on suitable compute; do not open fresh or prior test data before the Gate A evidence review.

### 2026-10-18 execution checkpoint

- [x] Live preflight confirmed all 12 train/validation roots contain `10,000` train and `1,000` validation scenarios, with the frozen three-reference roster. No test root was accessed.
- [x] Measured the local parent-scale bottleneck: compressed `.npz` shard loading dominates the anonymous pilot at roughly five minutes per 157-batch epoch on the current laptop; changing from zero to four loader workers did not improve measured local throughput. No scientific conclusion is drawn from this runtime observation.
- [ ] Transfer or launch the reviewed code on the approved compute target, resume `anonymous_seed_18`, then run the remaining controls and seeds.

### 2026-11-07 Gate A evidence review

- [x] Completed all 12 reviewed Gate A controls across seeds `18`, `36`, and `67` using train/validation data only. The strict artifact validator reports `12/12` completed and final-ready; no parent test split was opened.
- [x] Added deterministic artifact validation, per-control/per-seed aggregation, uncertainty intervals, resource totals, and a paired-seed evidence review under `scripts/`.
- [x] The paired overall validation metric does not support a sharing-cost claim in this run: conditioned minus independent is `-0.00318` and conditioned minus shared-trunk/heads is `-0.00415`, with all three seed differences negative in both comparisons. The corresponding 95% paired intervals include zero.
- [ ] Do not implement or train a disagreement-conditioned optimizer from this Gate A result. Retain the diagnostic/sharing-control result as the fallback study unless a separately justified design changes the decision protocol.

### 2026-11-07 post-Gate-A DCRP reframing

- [x] Locked the second novelty-ranked direction as disagreement-conditioned robust/Pareto allocation rather than generic gradient surgery.
- [x] Refreshed the focused reference pack with four directly related sources: Morephy-Net, non-trivial-fidelity neural-operator benchmarking, Operator Boosting, and MLMC neural-operator training. PDFs, hashes, notes, and status labels are recorded under `references-note/`.
- [x] Rewrote the README, canonical roadmap, and detailed training plan around DCRP, fixed-budget allocation, shuffled disagreement, and mean/worst-reference evaluation.
- [x] Implemented the pure R0 signal-analysis module and strict train/validation bundle contract without changing training.
- [x] Completed full R0 on 10,000 train and 1,000 validation scenarios; disagreement did not add supported predictive value, so the DCRP method branch is stopped and R1 is not run.
- [ ] Keep the reserved fresh-test pool closed until R4.

### 2026-11-08 spectral branch

- [x] Implemented bounded radial Fourier residual weighting and a train/validation spectral-band audit.
- [x] Completed the three-seed parent pilot against the horizon-weighted baseline; spectral weighting was slightly worse on mean and worst-reference relative `L2` for all seeds.
- [x] Stopped spectral preference expansion; retain the loss and audit as comparator infrastructure and keep the fresh test closed.

### 2026-11-18 optimizer research closure

- [x] Added the named loss-only `worst_reference` control and ran the matched seed-18 pilot; it was negative against the Pareto controls.
- [x] Added a fixed reference-loss-agreement gate to the Adam-space proposal blend; the seed-18 pilot was slightly worse on every validation summary and cost about 2.8x.
- [x] Closed the generic optimizer-metric branch against the MAdam/GUA prior-art boundary; the existing post-Adam alignment comparator remains a control.
- [x] Recorded the optimizer research exit decision in [`OPTIMIZER_RESEARCH_EXIT_REPORT.md`](OPTIMIZER_RESEARCH_EXIT_REPORT.md).
- [ ] Do not run more unregistered optimizer sweeps or open the fresh-test split without a new benchmark-level hypothesis and a frozen protocol.
