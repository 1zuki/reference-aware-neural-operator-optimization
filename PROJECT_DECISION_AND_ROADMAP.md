# Project Decision and Roadmap

## 1. Locked decision

This project is now focused on **DCRP: Disagreement-Conditioned Pareto Optimization for Solver-Conditioned Tsunami Neural Operators**.

The study asks whether disagreement among matched numerical references can condition a bounded allocation policy that improves the mean-versus-worst-reference trade-off of one shared tsunami neural operator under a fixed training budget. The model optimizer remains ordinary AdamW. The candidate contribution is the allocation policy over scenarios, horizons, and reference objectives.

## 2. Project identity

- **Repository name:** `reference-aware-neural-operator-optimization`
- **Repository description:** Research code for disagreement-conditioned Pareto optimization of solver-conditioned tsunami neural operators trained on matched numerical references.
- **Working paper title:** **DCRP: Disagreement-Conditioned Pareto Optimization for Solver-Conditioned Tsunami Neural Operators**
- **Internal method family:** `DCRP` (Disagreement-Conditioned Robust/Pareto allocation)
- **Candidate method:** bounded scenario sampling plus bounded reference weighting, only if the signal and pilot gates justify it.

The title states the method and application while avoiding a universal-optimizer claim.

## 3. Evidence carried forward from Gate A

The train/validation-only suite contains 12 final-ready runs across seeds `18`, `36`, and `67`. The conditioned model is currently best on the aggregate mean and worst-reference validation metrics; independent training is slightly better on one reference and worse on the other two. All three paired seed differences favor conditioning, but the 95% intervals include zero. Conditioned shared-parameter cosines were positive and directed probes were non-harmful.

This evidence supports a robust/Pareto allocation study while leaving negative transfer as a diagnostic question. The reserved final-test pool remains closed.

## 4. Scientific setting and hypothesis

The parent benchmark supplies matched scenarios evaluated by Hydrostatic, MUSCL-HR, and a weakly dispersive Boussinesq-type numerical reference. The local model is:

```text
f_theta(x, r) -> y_r
```

For each reference `r`, let `E_r(theta)` be the validation error. The objective vector is:

```text
E(theta) = [E_H(theta), E_M(theta), E_B(theta)]
```

The proposed pathway is:

```text
matched reference disagreement
        -> bounded scenario/reference risk allocation
        -> mean-versus-worst-reference Pareto trade-off
```

Disagreement is a model-form signal. It is not physical truth, measurement noise, or evidence that one reference is correct.

## 5. Decision gates

### Gate A: benchmark and sharing context

Complete the fixed architecture, data-lineage, train/validation, sharing-control, and resource protocol. Gate A is complete for the current snapshot. It did not establish a sharing-cost problem.

### Gate R0: information in disagreement

Using train/validation data only, test whether matched disagreement predicts per-scenario or per-horizon error after controlling for target energy, source amplitude, spatial variance, horizon, and baseline difficulty. Compare true matched disagreement with a stratified shuffle.

If disagreement adds no information, stop the DCRP method branch and retain the conditioned baseline study.

### Gate R1: low-compute pilot

Compare equal allocation, disagreement-only allocation, difficulty-only allocation, and one bounded loss-only robust baseline with fixed architecture, seeds, AdamW settings, checkpoint rules, and update budgets.

### Gate R2: component and shuffled ablation

Compare scenario allocation, reference weighting, the combined DCRP policy, and shuffled disagreement. The combined policy must add value beyond its components.

### Gate R3: confirmation

Freeze the method, preference, sampler floor, weight caps, metrics, and resource budget. Confirm across seeds `18`, `36`, and `67` or a predeclared replacement set.

### Gate R4: fresh test

Open the reserved fresh-test pool once after all method choices are frozen. Do not tune from final-test results.

## 6. Candidate objective and allocation policy

Use a small fixed preference set for validation:

```text
J_alpha = alpha * mean_r E_r + (1 - alpha) * max_r E_r
```

For matched scenario `i` and horizon `t`, compute pairwise absolute and normalized target disagreement `D_i,t`. Combine it with a smoothed baseline difficulty score `H_i,t`:

```text
q_i,t = normalize(D_i,t) + gamma * normalize(H_i,t)
p_i,t = (1 - rho) / N + rho * softmax(beta * q_i,t)
```

For reference `r`, compute a smoothed excess-risk score and use bounded weights:

```text
v_r = clip(1 / R + lambda * excess_r, v_min, v_max)
```

The combined DCRP loss is the normalized product of scenario/horizon allocation and reference weights. Every scenario and reference retains a nonzero floor. The first implementation uses one weighted forward/backward pass per batch and ordinary AdamW; disagreement is precomputed from matched targets.

## 7. Baselines and controls

1. Conditioned + equal scalarization + uniform sampling.
2. Fixed bounded robust reference weights.
3. Loss-only dynamic weighting (L-DRO-like or a transparent bounded approximation).
4. Difficulty-only scenario allocation.
5. Disagreement-only scenario allocation.
6. Stratified shuffled-disagreement allocation.
7. Shared trunk/reference heads and independent models as capacity and sharing controls.
8. One classical gradient-based multi-objective comparator only if compute permits.

Every comparison matches architecture, data, update count, checkpoint rule, seeds, and either compute or wall-clock budget. Report effective sample counts, memory, and runtime.

## 8. Prior-art boundary

Pareto multi-task learning, Group/L-DRO, dynamic loss weighting, active PDE data allocation, multi-fidelity operator learning, and compute-aware neural-operator training are established. The 2026 refresh in `references-note/` adds Morephy-Net, a non-trivial-fidelity neural-operator benchmark, Operator Boosting, and MLMC training.

The defensible claim is narrower: matched numerical-reference disagreement may be a useful conditioning signal for robust/Pareto allocation in a solver-conditioned tsunami benchmark, if it survives difficulty-only and shuffled controls.

## 9. Evaluation contract

Report the full per-reference error vector, mean and worst-reference error, horizon curves, disagreement-quantile error, supported tsunami diagnostics, effective sample counts, weight/floor behavior, wall time, peak memory, parameter and optimizer-state cost, seed-level uncertainty, and exact data/config/checkpoint lineage.

Keep numerical-reference discrepancy separate from physical validation. Calibration or coverage claims require an explicit uncertainty object and coverage measurement.

## 10. DS106 core and fallback

The DS106 core is one fixed tsunami neural-operator architecture, Gates A and R0–R2, a small baseline set, and a three-seed confirmation when compute allows. If the method gates fail, the deliverable is a rigorous null or diagnostic study rather than a forced optimizer claim.

Fallbacks:

- R0 fails: conditioned baseline plus evidence that disagreement adds no predictive information;
- R1/R2 fails: controlled comparison of robust/Pareto baselines and resource trade-offs;
- R3 fails: report the pilot with uncertainty and no final-test claim;
- all gates pass: a DCRP method paper or thesis continuation becomes justified.

## 11. Execution order

1. Preserve Gate A artifacts and benchmark contract.
2. Run R0 without changing training.
3. Freeze R1 configs and the baseline list.
4. Run the short train/validation pilot.
5. Run component and shuffled-control ablations.
6. Freeze the three-seed protocol.
7. Generate and verify the reserved fresh-test pool.
8. Evaluate once and write the report around the evidence.

## 12. Deferred extensions

Post-Adam projection or state alignment, learned routing, mixture-of-experts, spatial/spectral allocation, physics-informed losses, multiple backbones, a second PDE system, theory of disagreement-to-risk calibration, and journal-scale replication remain continuation options.

## 13. Provenance and source files

- [`sources/a.md`](sources/a.md) and [`sources/b.md`](sources/b.md) are temporary-chat critiques preserved as planning inputs.
- [`sources/shared_chatgpt_response.md`](sources/shared_chatgpt_response.md) archives the later shared discussion.
- [`sources/shared_chatgpt_response_earlier.md`](sources/shared_chatgpt_response_earlier.md) archives the earlier shared discussion.
- [`PLAN.md`](PLAN.md) contains the detailed DCRP mathematical plan, evidence gates, and extension ideas.
- The parent benchmark is the ignored `tsunami-surrogate/` checkout; this repository does not copy its private data, checkpoints, or credentials. Required loader/utilities and pooled-reference configuration snapshots remain vendored locally with provenance, while runtime parent imports use the `tsunami_surrogate` namespace.
- Literature and venue claims from shared chats are historical until verified against primary sources.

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

- [x] Reserve a separate fresh-test namespace and fail-closed generation contract: candidate seed 1729, exact parent generation/preprocess/evaluation config hashes, isolated raw/processed roots, and explicit Gate A/B and baseline-freeze prerequisites. No fresh split has been generated.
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
