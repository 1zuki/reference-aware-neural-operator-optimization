# Loss-only robust control

The optimizer comparison now has an explicit loss-only robust control named
`worst_reference`. It computes the smooth maximum of the per-reference base
losses and does not inspect gradients, AdamW moments, or candidate parameter
updates. The default base loss is the existing `horizon_weighted_mse`.

This control is required before making a stronger novelty claim for the
Adam-space reference-proposal comparator. It separates a benefit from simply
emphasizing the hardest numerical reference from a benefit that depends on
optimizer-transformed proposal geometry.

Example training configuration:

```yaml
train:
  loss: worst_reference
  worst_reference_base_loss: horizon_weighted_mse
  worst_reference_temperature: 0.05
```

The control is implemented and unit-tested. No new training result is claimed
until it is compared with equal AdamW and the proposal comparator under the
same parent-row protocol, seeds, update budget, checkpoint rule, and closed
test boundary. The first short seed-18 pilot is now recorded separately in
[`LOSS_ONLY_ROBUST_CONTROL_PILOT.md`](LOSS_ONLY_ROBUST_CONTROL_PILOT.md); it is
negative against the matched Pareto rows and does not justify a stronger claim.
