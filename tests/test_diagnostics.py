import torch

from src.evaluation.diagnostics import (
    collect_gradient_diagnostics,
    disagreement_metrics,
)
from src.models import FNO2D
from src.training.losses import build_loss


def test_disagreement_reports_absolute_and_relative_pair_values():
    targets = torch.zeros(2, 3, 1, 4, 4)
    targets[:, 1] = 2.0
    targets[:, 2] = 4.0
    metrics = disagreement_metrics(targets)
    assert metrics["absolute"].shape == (2, 3)
    assert torch.allclose(metrics["absolute"][:, 0], torch.full((2,), 2.0))
    assert torch.all(metrics["relative"] >= 0)


def test_gradient_diagnostics_reports_each_reference():
    inputs = torch.randn(2, 2, 8, 8)
    targets = torch.randn(2, 3, 1, 8, 8)
    model = FNO2D(2, 1, width=4, modes1=2, modes2=2, depth=1, padding=1)
    metrics = collect_gradient_diagnostics(
        model,
        inputs,
        targets,
        build_loss("mse"),
        num_references=3,
    )
    assert len(metrics["gradient_norms"]) == 3
    assert len(metrics["per_reference_parameter_norms"]) == 3
    assert len(metrics["pairwise_cosine"]) == 3
