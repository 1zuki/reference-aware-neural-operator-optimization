# Superseded spectral comparator plan

The active continuation is now
[`REFERENCE_GRADIENT_PLAN.md`](REFERENCE_GRADIENT_PLAN.md). This document
records the completed spectral audit and pilot as historical comparator
evidence.

This branch was tested after the disagreement and Pareto branches failed their
improvement gates. The implementation provides a bounded radial Fourier loss
and a residual spectrum audit, but the parent pilot did not support it as a
better method.

The loss is `spectral_weighted_mse` in `src/training/losses.py`. It applies
mean-one radial weights to Fourier residual energy and retains the existing
horizon weighting. `src/evaluation/spectral.py` reports residual and target
energy by frequency band.

Pilot status: **stopped after the first three-seed comparison**. Spectral
weighting was slightly worse than the horizon-weighted baseline on mean and
worst-reference relative `L2` for all three seeds. The detailed result is in
`SPECTRAL_PILOT_REPORT.md`.

The loss remains available as a transparent comparator. A future continuation
needs a new, evidence-backed hypothesis, such as a specific temporal-frequency
failure or a measurable high-frequency diagnostic, before more tuning.

The audit entrypoint is `scripts/audit_spectral_bundle.py`; it writes a
train/validation-only radial-band report from an R0 prediction bundle.
