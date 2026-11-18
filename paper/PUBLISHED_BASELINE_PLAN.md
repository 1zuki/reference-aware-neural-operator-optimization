# Published optimizer comparison: design only

This document originally proposed an extension without new training. On 2026-11-18, the user authorized implementation, verification, and the matched CAGrad → AdamW pilot only. Its fixed execution protocol is in [CAGRAD_PILOT_PROTOCOL.md](../CAGRAD_PILOT_PROTOCOL.md). Other methods remain proposals, and fresh-test access remains forbidden. The pre-existing analysis bundle is not overwritten by the new campaign.

## Why this matters

The current study evaluates local reference-aware rules. It cannot establish how CAGrad, PCGrad, ConFIG, MAdam, or GUA perform on the tsunami task. A credible broader optimizer comparison needs published methods as controls, not only failed variants of our own rules. Strong results on the authors' tasks motivate transfer experiments; they do not prove a gain here. References below use the IDs in [DRAFT.md](DRAFT.md).

## Recommended order

| Priority | Comparison | Question | Current status |
|---|---|---|---|
| First | Equal-reference AdamW versus CAGrad → AdamW [R5] | Does a published average/worst-local-improvement direction help under the established base optimizer? | Proposed; the AdamW composition must be named explicitly |
| Second | PCGrad → AdamW [R4] against the same baseline | Does pairwise projection behave differently from CAGrad? | Proposed; preserve seeded projection order |
| Separate paired block | CAGrad → Adam versus CAGrad → MAdam/Adam [R9] | Does the metric wrapper help with the reconciler and base optimizer fixed? | Proposed; pin v2 and official implementation before porting |
| Optional, after the core matrix | ConFIG → a stated base optimizer [R8], or the published GUA pipeline [R10] | Are conflict-free construction or proposal projection useful for these supervised objectives? | Not required for the first bounded extension |
| Separate research direction | An AL4PDE acquisition strategy versus random acquisition [R12] | Which scenarios should be simulated or acquired? | Out of this fixed-data optimizer comparison |

MAdam is a wrapper around a specified multi-objective reconciler and Adam. It is not a complete experimental condition without those choices. Do not silently replace Adam with AdamW and call it an exact reproduction. For the proposed MAdam block, use the same Adam and weight-decay convention in both arms, initially zero decay, and treat the pair as a separate objective-execution experiment. An AdamW adaptation could be studied later with a matched control and a clearly labeled derivation. It should not be pooled with the original AdamW comparison to attribute an effect to MAdam alone.

## Minimal bounded matrix

Use the primary three-reference conditioned FNO. Keep the pair baseline as sensitivity context; do not remove Hydrostatic to obtain a better optimizer score.

1. Core block: equal-reference AdamW, CAGrad → AdamW, and PCGrad → AdamW on seeds `18`, `36`, and `67`.
2. Optional metric block: CAGrad → Adam and CAGrad → MAdam/Adam on the same three seeds, analyzed only as paired contrasts within that block.
3. Retain the existing proposal blend as an exploratory comparator, not a published baseline or an established method.

The four-epoch, 476-batch, 63-row protocol provides a directly comparable short-budget pilot, not a convergence experiment. A longer study would need its horizon, scheduler, checkpoint rule, and entire control matrix fixed before it starts; a short-budget null must not silently veto a method that may have different convergence behavior. No longer run is selected or authorized here.

Reuse the existing AdamW results only after verifying the scientific config, initialization, batch order, normalization, and selected-checkpoint rule. For pass-count accounting, existing histories are useful. Historical wall times collected on different days or hardware states do not form a controlled speed benchmark. If a future speed claim matters, measure its controls in the same documented runtime environment.

## Implementation gate before any future pilot

- Pin each official source revision and algorithm settings; record any deviation. Fix a small, equal validation-tuning allowance per method before seeing new results, rather than granting extra tuning to a favored rule.
- Treat each reference's horizon-weighted supervised loss as an objective. Share the same initialization and independent solver-row batches across paired runs.
- Verify that the FNO's complex Fourier weights are represented as real/imaginary coordinates for real gradient dot products. Check the reference algorithm's flattening, zero-gradient cases, norm scaling, clipping position, and state handling.
- For CAGrad, verify the small simplex solve against the published objective and its residual; for PCGrad, preserve the specified task-order randomization. For MAdam, verify preference and moment updates against the pinned implementation, including the actual backward-pass requirements.
- Use synthetic problems to check implementation agreement and finite behavior. Passing this gate establishes faithful implementation, not superiority over AdamW on every synthetic seed. The earlier local trust-region gate does not disqualify unrelated published methods.

## Evaluation and interpretation

Keep architecture, data, normalization, batches, base-optimizer settings within each block, learning-rate schedule, validation cadence, and checkpoint selection fixed. Freeze the checkpoint metric `val_rel_l2`, including the existing `min_delta` rule; evaluate worst-reference and mean-reference errors at that checkpoint. Record the full per-reference vector and exact optimizer steps, forward/backward passes, time, memory, and solver overhead. Multiple backward passes can share one forward graph, so count them independently.

Primary contrast: paired candidate-minus-baseline worst-reference normalized-target relative $L_2$ at equal optimizer steps. Secondary contrasts: mean-reference error, per-reference regression, and measured resource cost. Report all three seeds and descriptive paired intervals; neither a zero-crossing interval nor three favorable signs establishes equivalence or a confirmed general advantage. Equal-step and equal-compute claims must remain distinct. A future equal-wall-time comparison needs a predeclared budget and checkpoint schedule, not a post hoc division of error by runtime.

AL4PDE-style work would require its own acquisition budget, eligible training pool, random-selection control, simulator-query counts, and surrogate retraining costs. Its reported worst-case errors should not be equated with our maximum over numerical references. A retrospective pool study must be labeled as such; it would not establish savings in generation of the data already available. It has no reason to access the reserved fresh-test pool during development.

Until these comparisons exist, write **“the evaluated local update rules have not established a reliable advantage at this budget”**, not **“reference-aware optimization does not work.”**
