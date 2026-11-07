from __future__ import annotations

import torch

from src.evaluation.diagnostics import disagreement_metrics


def test_disagreement_metrics_returns_reference_averages_per_horizon():
    targets = torch.zeros(2, 3, 4, 3, 3)
    targets[:, 1] = 1.0
    metrics = disagreement_metrics(targets)
    assert metrics["absolute"].shape == (2, 4)
    assert metrics["relative"].shape == (2, 4)
    assert torch.all(metrics["absolute"] > 0)
    assert torch.all(metrics["relative"] > 0)
