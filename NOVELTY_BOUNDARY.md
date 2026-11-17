# Novelty boundary

This project should make a narrow, evidence-supported claim. The literature
pack already closes several broader claims.

| Mechanism | Established precedent | What this project can still test |
| --- | --- | --- |
| Multi-objective gradient balancing | MGDA, Pareto MTL, PCGrad, CAGrad, Nash-MTL, unitary scalarization | Whether matched numerical references require a different update signal under a fixed neural-operator benchmark. |
| Worst-case or average/worst weighting | Group DRO and L-DRO | Whether solver-reference structure adds value beyond loss-only robust weighting. |
| Optimizer-metric correction | MAdam and GUA/gradient-update-mismatch work | Existing post-Adam alignment is a control; novelty must come from matched-reference information, not generic metric correction. |
| Multi-operator architecture | MODNO and multi-fidelity neural operators | Whether an optimizer effect survives fixed capacity and sharing controls. |
| Operator allocation and Pareto compute | Active PDE learning, MLMC neural-operator training, Operator Boosting | Whether reference-aware update allocation improves accuracy under the same update budget. |

## Defensible current wording

The current implementation is an **Adam-space reference-proposal comparator for
solver-conditioned tsunami neural operators**. It is a domain-specific method
hypothesis built from matched numerical references and bounded AdamW proposals.
The current evidence supports it as an exploratory comparator with a positive
but uncertain validation direction.

## Wording to avoid

Do not call it a new universal optimizer, the first reference-aware optimizer,
state of the art, or a Pareto optimizer for neural operators. Those claims are
broader than the current prior art and evidence.

## Required controls before a stronger claim

1. Equal AdamW under the parent row protocol.
2. The first-order proposal blend.
3. The implemented `worst_reference` loss-only robust control, or a clearly
   scoped dynamic worst-reference weighting rule.
4. The existing post-Adam alignment control, with MAdam/GUA treated as the
   generic prior-art boundary.
5. A closed fresh test after the analysis and checkpoint rule are frozen.

The current repository has the first-order comparator, preregistered paired
evidence, the named loss-only robust control implementation, and an existing
post-Adam optimizer-metric control. A fixed reference-loss gate on the proposal
blend was also negative in a short pilot. The stronger novelty claim remains
open and no fresh-test access is justified.
