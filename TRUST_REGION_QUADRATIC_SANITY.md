# Reference-conditional trust-region quadratic gate

This is the synthetic gate for the proposed reference-conditional trust-region
update. It compares equal-gradient AdamW with bounded reference-conditioned
Adam proposals on three conflicting anisotropic quadratic objectives.

## Frozen protocol

- Seeds: `18`, `36`, `67`, `1729`, `2718`
- Steps: `160`
- Learning rate: `0.08`
- Trust radius: `0.35` times the baseline Adam proposal norm
- Loss-increase slack: `0.02` relative to the current per-objective loss
- Candidate blend fractions: `0.25`, `0.5`, `1.0`
- Gate: at least 4/5 seeds improve worst objective loss, with no regression

## Result

All trajectories remained finite. The candidate improved worst loss on only 2/5
seeds and regressed on 3/5:

```text
seed 18: +0.000447149
seed 36: -0.000465835
seed 67: +0.000361634
seed 1729: -0.000942931
seed 2718: -0.001694032
```

The synthetic gate therefore **fails**. The trust-region optimizer is not
implemented in the real training engine, and no matched parent three-seed pilot
is authorized from this branch. The machine-readable result is
[`TRUST_REGION_QUADRATIC_SANITY.json`](TRUST_REGION_QUADRATIC_SANITY.json).

This failure rules out this fixed trust-region rule and protocol. It does not
prove that every future reference-conditional optimizer is impossible.
