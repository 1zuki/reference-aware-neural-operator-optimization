from __future__ import annotations

import torch

from src.training.losses import build_loss, pareto_scalarized_loss, worst_reference_loss


def _inputs():
    prediction = torch.tensor([1.0, 1.0, 2.0, 2.0, 4.0, 4.0]).view(6, 1, 1, 1)
    target = torch.zeros_like(prediction)
    reference_index = torch.tensor([0, 0, 1, 1, 2, 2])
    return prediction, target, reference_index


def test_pareto_alpha_one_is_equal_reference_scalarization():
    prediction, target, reference_index = _inputs()
    loss = pareto_scalarized_loss(
        prediction,
        target,
        reference_index,
        torch.nn.functional.mse_loss,
        alpha=1.0,
    )
    assert torch.allclose(loss, torch.tensor(7.0))


def test_pareto_alpha_zero_emphasizes_the_worst_reference():
    prediction, target, reference_index = _inputs()
    loss = pareto_scalarized_loss(
        prediction,
        target,
        reference_index,
        torch.nn.functional.mse_loss,
        alpha=0.0,
        temperature=0.05,
    )
    assert loss >= torch.tensor(16.0)
    assert loss > torch.tensor(7.0)


def test_named_worst_reference_loss_matches_pareto_alpha_zero():
    prediction, target, reference_index = _inputs()
    direct = worst_reference_loss(
        prediction,
        target,
        reference_index,
        torch.nn.functional.mse_loss,
        temperature=0.05,
    )
    pareto = pareto_scalarized_loss(
        prediction,
        target,
        reference_index,
        torch.nn.functional.mse_loss,
        alpha=0.0,
        temperature=0.05,
    )
    assert torch.allclose(direct, pareto)


def test_pareto_builder_requires_reference_indices():
    loss = build_loss(
        "pareto_scalarized",
        {"pareto_alpha": 0.5, "pareto_temperature": 0.05, "pareto_base_loss": "mse"},
    )
    prediction, target, reference_index = _inputs()
    assert torch.isfinite(loss(prediction, target, reference_index))


def test_named_worst_reference_builder_requires_reference_indices():
    loss = build_loss(
        "worst_reference",
        {
            "worst_reference_base_loss": "mse",
            "worst_reference_temperature": 0.05,
        },
    )
    prediction, target, reference_index = _inputs()
    assert torch.isfinite(loss(prediction, target, reference_index))
