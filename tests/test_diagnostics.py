import torch

from src.evaluation.diagnostics import (
    adamw_step_with_diagnostics,
    collect_gradient_diagnostics,
    disagreement_metrics,
    optimizer_state_memory_bytes,
    parameter_memory_bytes,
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
    assert metrics["forward_passes"] == 3
    assert metrics["backward_passes"] == 3


def test_adamw_diagnostics_matches_applied_update():
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.1)
    prediction = model(torch.randn(4, 3))
    prediction.square().mean().backward()

    metrics = adamw_step_with_diagnostics(model, optimizer)

    assert metrics["parameter_count"] == 8
    assert metrics["parameter_tensors"] == 2
    assert metrics["candidate_update_norm"] > 0.0
    assert metrics["applied_update_norm"] > 0.0
    assert metrics["candidate_applied_cosine"] > 0.999999
    assert metrics["candidate_applied_relative_l2_error"] < 1.0e-5
    assert optimizer_state_memory_bytes(optimizer) > 0
    assert parameter_memory_bytes(model) > 0


def test_adamw_diagnostics_matches_complex_fno_update_after_warmup():
    model = FNO2D(2, 1, width=4, modes1=2, modes2=2, depth=1, padding=1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.1)
    inputs = torch.randn(2, 2, 8, 8)
    targets = torch.randn(2, 1, 8, 8)

    for _ in range(2):
        optimizer.zero_grad(set_to_none=True)
        (model(inputs).sub(targets).square().mean()).backward()
        metrics = adamw_step_with_diagnostics(model, optimizer)

    assert metrics["candidate_applied_cosine"] > 0.99999
    assert metrics["candidate_applied_relative_l2_error"] < 1.0e-5
