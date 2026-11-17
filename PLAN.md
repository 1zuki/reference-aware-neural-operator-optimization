# Historical DCRP plan (superseded)

The disagreement-conditioned branch below is historical. Full R0 failed, and
the Pareto and spectral continuations also stopped. The final research
direction is documented in
[`OPTIMIZER_RESEARCH_EXIT_REPORT.md`](OPTIMIZER_RESEARCH_EXIT_REPORT.md).

## Status and purpose

This file preserves the historical post-Gate-A design for the DS106
optimization-and-applications project. The full R0 gate failed, the later
optimizer controls are mixed or negative, and the active deliverable is the
conditioned AdamW baseline plus a defensible benchmark/null result.

The active direction is **combined disagreement-conditioned robust/Pareto allocation**. The training optimizer remains ordinary AdamW. The candidate contribution is a bounded allocation policy that decides how much attention goes to matched scenarios, horizons, and numerical-reference objectives when their targets disagree.

No new optimizer or training run is authorized by this document. The method branch opens only after the signal and pilot gates below pass. Until then, the repository records a research design and a literature boundary.

## 1. Decision from Gate A

The train/validation-only Gate A suite contains 12 final-ready runs across three seeds and four controls. The solver-conditioned model is currently best on the aggregate mean and worst-reference validation metrics, while independent training is slightly better for one reference and worse for the other two. Paired seed intervals include zero. Shared-parameter cosine diagnostics were positive in the conditioned runs and directed probes were non-harmful.

Therefore:

- the project does not claim negative transfer;
- a conflict-removal optimizer is not the default method;
- the conditioned model plus equal-weight AdamW is the primary null;
- the research question moves from “can we remove harmful conflict?” to “can matched numerical-reference disagreement improve a declared mean-versus-worst-reference allocation?”

The reserved final-test pool remains closed until the method, baseline list, metric, and analysis are frozen.

## 2. Research question and contribution boundary

### Main question

> Does matched disagreement among plausible numerical references contain information that can improve a robust/Pareto training allocation for a shared solver-conditioned tsunami neural operator under a fixed compute budget?

The proposed pathway is:

```text
matched reference disagreement
        -> bounded scenario/reference risk allocation
        -> mean-versus-worst-reference trade-off
```

Each arrow is an empirical claim. Disagreement is a model-form signal, not measurement noise and not a statement that one solver is ground truth.

### Defensible contribution

The strongest defensible claim is an application-specific optimization study:

> A controlled evaluation of whether matched, scenario-dependent numerical-reference geometry improves a bounded mean/worst-reference allocation policy beyond equal scalarization, loss-only robust weighting, difficulty-only allocation, and shuffled-disagreement controls.

Pareto multi-task learning, DRO, dynamic loss weighting, active PDE data allocation, multi-fidelity operator learning, and compute-aware operator training are already established families. The project cannot claim novelty from a weighted sum, a worst-case objective, a generic Pareto search, or a new name for gradient surgery. The possible novelty is the use and evaluation of **matched numerical-reference disagreement** as the conditioning signal.

## 3. Scientific setting

The parent benchmark evaluates identical tsunami scenarios with three numerical references:

- Hydrostatic (`H`);
- MUSCL-HR (`M`);
- a study-defined weakly dispersive Boussinesq-type reference (`B`).

The local model is a solver-conditioned neural operator:

\[
f_\theta(x,r) \rightarrow \hat y_r,
\]

where `x` is the matched scenario and `r` is the reference identity. Targets remain aligned across references and requested horizons.

For reference `r`, let `E_r(\theta)` be the held-out denormalized error and define the objective vector:

\[
\mathbf E(\theta)=[E_H(\theta),E_M(\theta),E_B(\theta)].
\]

The primary reporting summaries are the full vector, its mean, and its maximum. The maximum is a worst-reference safeguard, not a claim that the worst reference is universally correct.

## 4. Proposed DCRP objective

### 4.1 Robust/Pareto preference

Use a small, predeclared set of fixed preferences rather than a large optimizer sweep:

\[
J_\alpha(\theta)=\alpha\,\frac{1}{R}\sum_{r\in\mathcal R}E_r(\theta)+(1-\alpha)\max_{r\in\mathcal R}E_r(\theta),
\]

with `R=3` and a declared set such as `alpha ∈ {0.25, 0.5, 0.75}`. The equal-weight AdamW run corresponds to the primary null. If a smooth surrogate is required for training, use a temperature-controlled log-sum-exp and report the exact max at validation.

A preference is selected using train/validation evidence only. The final test is evaluated once after the choice is frozen.

### 4.2 Matched disagreement

For scenario `i`, horizon `t`, and reference pair `(r,s)`, compute a declared denormalized discrepancy such as

\[
D_{i,t}^{r,s}=d(y_{i,t,r},y_{i,t,s}),
\]

and preserve both absolute and scale-normalized forms. A global score may be the robust pairwise median or mean after horizon normalization, but pairwise and horizon-level values remain available for analysis.

Do not divide by a near-zero target norm without an epsilon and a stability check. Report disagreement-stratified error and target-energy controls so amplitude is not mistaken for a solver-specific signal.

### 4.3 Scenario and horizon allocation

Let `h_{i,t}` be a smoothed baseline difficulty score, for example an exponential moving average of reference-specific residuals or a declared precomputed difficulty proxy. Standardize `D` and `h` using training data only:

```text
q_i,t = normalize(D_i,t) + gamma * normalize(h_i,t)
```

A bounded sampling distribution is

```text
p_i,t = (1 - rho) / N + rho * softmax(beta * q_i,t),
```

where `rho < 1` supplies a uniform floor and `beta` is fixed before the final test. If horizon sampling is not implemented, retain horizon-aware weighting in the loss and state that limitation.

### 4.4 Reference allocation

Let `a_r` be a smoothed excess-risk score based on training or validation history available at the current checkpoint. Use a bounded reference weight:

```text
v_r = clip(1 / R + lambda * a_r, v_min, v_max)
```

The combined DCRP batch weight is the normalized product of the scenario/horizon allocation and reference weight. Every scenario and reference retains nonzero mass. A policy that collapses onto one reference, one solver pair, or a few high-disagreement cases is a failure mode.

The training loss remains a weighted supervised loss optimized by AdamW. The first implementation should require one forward/backward pass per batch and use precomputed target disagreement. Per-reference gradient projection is deferred.

## 5. Required controls and ablations

### Baselines

1. Conditioned model + equal scalarization + uniform sampling.
2. Fixed bounded robust reference weights without disagreement.
3. Loss-only dynamic reference weighting (L-DRO-like or a transparent bounded approximation).
4. Difficulty-only scenario allocation.
5. Disagreement-only scenario allocation with a uniform floor.
6. Shuffled-disagreement allocation stratified by reference pair and horizon.
7. Shared trunk + reference-specific heads and independent models as Gate-A context controls.
8. One classical multi-objective optimizer control only if compute permits; it is a comparator, not the proposed contribution.

### DCRP ablations

- scenario allocation only;
- reference weighting only;
- combined allocation;
- absolute versus normalized disagreement;
- true versus shuffled disagreement;
- global versus horizon-aware disagreement;
- fixed `alpha` values;
- several `rho`, `beta`, and weight-cap values chosen on validation only;
- uniform floor on versus off as a stress test, with off treated as a safety failure if collapse occurs.

The combined policy earns a positive result only if it adds information beyond its components and the loss-only/difficulty-only baselines.

## 6. Evidence gates

### Gate R0 — signal, no training

Using only train/validation data, test whether disagreement predicts baseline per-scenario or per-horizon error after controlling for target energy, source amplitude, spatial variance, horizon, and single-reference difficulty. Use grouped or paired uncertainty; scenario rows are repeated measurements, not independent solver pairs.

The active implementation is `src/evaluation/r0_signal.py` and
`scripts/run_r0_signal.py`. It accepts one strict bundle per split with
`inputs [N,C,H,W]`, `targets [N,R,T,H,W]`, fixed-baseline `predictions` with the
same shape, unique `reference_names`, unique `scenario_id`, and metadata that
declares exactly `split: train` or `split: val`. It fits the controls on train,
evaluates on validation, reports grouped scenario bootstrap intervals, and
compares true disagreement with a per-horizon stratified shuffle. Test paths and
test metadata are rejected.

**Pass:** disagreement adds out-of-sample predictive value or a stable stratified risk pattern beyond difficulty. **Fail:** continue with the conditioned baseline and report that disagreement is not actionable.

**Observed full-run result (2026-11-08):** on all 10,000 train and 1,000
validation scenarios, the augmented-minus-control validation RMSE difference
was `+3.60e-7` with a grouped scenario bootstrap 95% interval of
`[-3.75e-4, +4.18e-4]`. The train-cutpoint risk-stratification slope was
`-0.14145` and was
non-monotonic. The shuffled control was also near zero. R0 therefore fails;
the DCRP allocation branch is stopped and R1 is not run.

### Gate R1 — short pilot

Run equal allocation, disagreement-only allocation, difficulty-only allocation, and one bounded robust weighting condition on a reduced train/validation budget. Keep architecture, seed, AdamW settings, checkpoint rule, and update budget fixed.

**Pass:** a candidate improves the declared mean/worst objective without material per-reference regression and without a resource surprise. **Fail:** do not combine components or open the test pool.

### Gate R2 — component ablation

Freeze the candidate family and compare both components, the combined method, and shuffled disagreement. Require the combined method to beat or clarify its components under matched compute.

### Gate R3 — three-seed confirmation

Freeze the method, baseline list, metric, preference, sampler floor, caps, and resource budget. Use seeds `18`, `36`, and `67` or a predeclared replacement set. Report seed-level intervals and disagreement-stratified performance.

### Gate R4 — fresh-test evaluation

Open the reserved test pool once, after the method and analysis are frozen. Do not tune `alpha`, `rho`, `beta`, caps, or the primary metric from the final-test result.

## 7. Evaluation contract

### Accuracy and robustness

- per-reference denormalized RMSE, MAE, and relative `L2`;
- full error vector `[E_H,E_M,E_B]`;
- mean and worst-reference error;
- horizon-wise curves;
- error by disagreement quantile;
- supported tsunami trajectory, gauge, peak, or arrival-time diagnostics;
- calibration or coverage only if an explicit uncertainty object is implemented.

### Allocation behavior

- effective sample count and sampling entropy;
- reference-weight trajectories and cap/floor hits;
- disagreement-stratified counts;
- per-reference validation loss and contribution to `J_alpha`;
- convergence and checkpoint behavior.

### Resources and provenance

- wall time, peak memory, parameter count, optimizer-state size, and forward/backward pass counts;
- update count and matched budget across methods;
- data and checkpoint lineage;
- config hashes, seed list, and train/validation/test roles;
- explicit separation of numerical-reference discrepancy from physical truth.

## 8. Success and stop conditions

A supported method result requires:

- lower or equal `J_alpha` and worst-reference error;
- no material unexplained regression for one reference;
- improvement over equal scalarization, loss-only robust weighting, and difficulty-only allocation;
- true disagreement better than the stratified shuffled control;
- consistent direction across seeds;
- acceptable time, memory, and effective-sample cost.

Stop the method branch if disagreement adds no information, shuffled disagreement performs similarly, equal allocation dominates, the gain is only on the tuning metric, or the result disappears under matched compute or across seeds. A null result remains a valid DS106 study.

## 9. Execution order

1. Preserve the parent benchmark contract and Gate-A artifacts.
2. Run R0 with no training changes.
3. Freeze the R1 pilot configs and baseline list.
4. Run the short train/validation pilot only if R0 passes.
5. Run component and shuffled-control ablations.
6. Freeze the DCRP protocol and three-seed comparison.
7. Generate and independently verify the reserved fresh-test pool.
8. Evaluate once on that pool.
9. Write the DS106 report around the evidence, including null outcomes.

## 10. DS106 and paper positioning

Recommended signup title:

> **When the Solver Is the Label: A Multi-Reference Benchmark for Tsunami Neural Operators**

Short description:

> A controlled train/validation study of how numerical-reference choice, solver conditioning, and optimizer updates affect a tsunami neural operator, with explicit null and negative results.

This title is attractive and honest about the final evidence. It does not promise
a universal optimizer or a final-test improvement.

## 11. Deferred extensions

- post-Adam update projection or GUA-style state alignment;
- learned bilevel routing or mixture-of-experts;
- spatial/spectral disagreement routing;
- a physics-informed conservation objective;
- multiple neural-operator backbones;
- a second PDE system;
- theory of optimal disagreement-to-risk calibration;
- journal-scale replication beyond the DS106 core.

These are continuation options only.

## 12. Reading and source map

The focused reference pack in [`references-note/`](references-note/) contains 28 verified or conservatively labeled sources. The 2026 refresh is especially important:

- Morephy-Net shows that Pareto optimization in operator training is already established;
- the non-trivial-fidelity benchmark shows that model-form gaps can change which multi-fidelity strategy works;
- Operator Boosting shows a separate accuracy/parameter Pareto frontier for PDE surrogates;
- MLMC training shows that sample allocation can define an accuracy/compute Pareto curve.

Together these papers narrow the novelty boundary and strengthen the DCRP framing: the potentially new element is matched numerical-reference disagreement as a conditioning signal for a robust/Pareto allocation policy, tested with shuffled and difficulty-only controls.
