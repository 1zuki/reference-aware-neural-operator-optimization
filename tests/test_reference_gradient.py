from __future__ import annotations

import torch

from src.training.reference_gradient import ReferenceGradientBalancer


def test_balancer_keeps_equal_update_when_gate_is_closed():
    balancer = ReferenceGradientBalancer()
    gradients = [
        [torch.tensor([1.0, 0.0])],
        [torch.tensor([1.0, 0.0])],
        [torch.tensor([1.0, 0.0])],
    ]

    combined, stats = balancer.combine(gradients)

    assert stats["reference_gradient_gate"] == 0.0
    assert torch.allclose(combined[0], torch.tensor([1.0, 0.0]))


def test_balancer_downweights_large_reference_gradient():
    balancer = ReferenceGradientBalancer(ema_decay=0.0)
    gradients = [
        [torch.tensor([1.0, 0.0])],
        [torch.tensor([0.0, 2.0])],
        [torch.tensor([0.0, 4.0])],
    ]

    combined, stats = balancer.combine(gradients)

    assert stats["reference_gradient_gate"] == 1.0
    assert stats["reference_gradient_norm_ratio"] == 4.0
    assert stats["reference_gradient_weight_2"] < stats["reference_gradient_weight_0"]
    assert torch.isfinite(combined[0]).all()
    assert 0.5 <= stats["reference_gradient_weight_2"] <= 2.0


def test_balancer_supports_complex_fourier_gradients_and_state_roundtrip():
    first = torch.tensor([1.0 + 2.0j, 0.5 - 0.25j])
    second = torch.tensor([0.5 + 0.5j, 1.0 - 1.0j])
    balancer = ReferenceGradientBalancer(ema_decay=0.0)
    balancer.combine([[first], [second]])

    restored = ReferenceGradientBalancer()
    restored.load_state_dict(balancer.state_dict())

    assert restored.state_dict()["ema_weights"] is not None
    assert torch.equal(
        restored.state_dict()["ema_weights"], balancer.state_dict()["ema_weights"]
    )


def test_loss_aware_balancer_upweights_higher_loss_reference():
    balancer = ReferenceGradientBalancer(
        ema_decay=0.0,
        loss_weight_exponent=0.5,
        loss_min_weight=0.5,
        loss_max_weight=2.0,
    )
    gradients = [
        [torch.tensor([1.0, 0.0])],
        [torch.tensor([0.0, 2.0])],
        [torch.tensor([0.0, 4.0])],
    ]

    _, stats = balancer.combine(gradients, [1.0, 1.0, 4.0])

    assert stats["reference_gradient_gate"] == 1.0
    assert (
        stats["reference_gradient_loss_weight_2"]
        > (stats["reference_gradient_loss_weight_0"])
    )
