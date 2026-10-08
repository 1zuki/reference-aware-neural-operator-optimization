import torch

from src.evaluation.diagnostics import disagreement_metrics


def test_disagreement_reports_absolute_and_relative_pair_values():
    targets = torch.zeros(2, 3, 1, 4, 4)
    targets[:, 1] = 2.0
    targets[:, 2] = 4.0
    metrics = disagreement_metrics(targets)
    assert metrics["absolute"].shape == (2, 3)
    assert torch.allclose(metrics["absolute"][:, 0], torch.full((2,), 2.0))
    assert torch.all(metrics["relative"] >= 0)
