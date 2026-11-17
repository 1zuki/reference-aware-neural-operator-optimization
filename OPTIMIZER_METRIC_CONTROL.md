# Optimizer-metric control decision

The literature review closes the generic optimizer-metric branch as a novelty
route. MAdam treats metric-aware multi-objective Adam as a solver–optimizer
coupling correction, while GUA treats post-optimizer conflict removal as an
update-level control. A new implementation that only changes Adam's diagonal
metric or projects an update after Adam would overlap those mechanisms.

This repository already contains the appropriate applied-update control:
`SoftReferenceUpdateAlignment` reconstructs the AdamW proposal and applies a
bounded reference-aware correction. The full three-seed confirmation is
recorded in `REFERENCE_UPDATE_ALIGNMENT_PILOT_REPORT.md`:

- worst-reference relative $L_2$ improved on two of three seeds;
- the paired interval included zero;
- train cost increased by roughly 1.47x to 2.00x;
- the policy remains a comparator and did not justify opening the fresh test.

The stronger proposal-blend comparator is also Adam-space and has a mixed,
uncertain confirmation. Therefore the project will not add a separate MAdam
clone or generic post-Adam projection and call it novel. Any remaining method
hypothesis must use information specific to matched numerical references, such
as a validated disagreement-conditioned decision about when update protection
is useful or harmful.

This decision does not claim that the existing comparator reproduces MAdam or
GUA exactly. It records the overlap boundary and prevents an unsupported
generic optimizer claim.
