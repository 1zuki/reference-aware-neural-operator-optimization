from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.optimize import minimize

from src.training.cagrad import CAGrad


def test_direction_matches_published_dual_and_trust_ball():
    gradients = np.array([[1.2, -0.4, 0.5], [-0.5, 1.6, 0.8], [0.1, 0.3, -0.2]])
    mean = gradients.mean(axis=0)
    radius = 0.4 * np.linalg.norm(mean)
    objective = lambda w: (
        (w @ gradients) @ mean + radius * np.linalg.norm(w @ gradients)
    )
    solution = minimize(
        objective,
        np.ones(3) / 3,
        method="SLSQP",
        bounds=[(0, 1)] * 3,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
        options={"ftol": 1e-12, "maxiter": 500},
    )
    assert solution.success
    weighted = solution.x @ gradients
    expected = mean + radius * weighted / np.linalg.norm(weighted)
    observed, stats = CAGrad(rescale=0).combine(
        [[torch.tensor(row)] for row in gradients]
    )
    np.testing.assert_allclose(observed[0].numpy(), expected, atol=2e-6)
    assert np.linalg.norm(observed[0].numpy() - mean) <= radius + 1e-8
    weights = np.array([stats[f"cagrad_weight_{i}"] for i in range(3)])
    # An independent dense simplex scan bounds the achieved dual objective.
    grid = [
        objective(np.array([a, b, 1 - a - b]))
        for a in np.linspace(0, 1, 81)
        for b in np.linspace(0, 1 - a, 81)
    ]
    assert objective(weights) <= min(grid) + 1e-7
    scaled, _ = CAGrad(rescale=1).combine([[torch.tensor(row)] for row in gradients])
    torch.testing.assert_close(scaled[0], observed[0] / 1.16)


def test_complex_geometry_matches_explicit_real_coordinates():
    vectors = [
        torch.tensor([1 + 2j, -0.5j], dtype=torch.complex128),
        torch.tensor([-1 + 0.2j, 0.3 + 0.6j], dtype=torch.complex128),
        torch.tensor([0.5 - 0.2j, -0.1 + 0.4j], dtype=torch.complex128),
    ]
    combined, _ = CAGrad().combine([[value] for value in vectors])
    real, _ = CAGrad().combine(
        [[torch.view_as_real(value).reshape(-1)] for value in vectors]
    )
    torch.testing.assert_close(torch.view_as_real(combined[0]).reshape(-1), real[0])


def test_zero_c_recovers_equal_gradient_with_unused_parameters():
    gradients = [[torch.tensor([2.0]), None], [None, None], [torch.tensor([4.0]), None]]
    combined, _ = CAGrad(c=0).combine(gradients)
    torch.testing.assert_close(combined[0], torch.tensor([2.0]))
    assert combined[1] is None


def test_zero_and_cancelled_gradients_are_finite():
    for values in ([0.0, 0.0, 0.0], [1.0, -1.0, 0.0]):
        combined, _ = CAGrad().combine([[torch.tensor([value])] for value in values])
        torch.testing.assert_close(combined[0], torch.zeros(1))


def test_nonfinite_and_invalid_settings_fail_closed():
    with pytest.raises(FloatingPointError):
        CAGrad().combine([[torch.tensor([float("nan")])], [torch.ones(1)]])
    with pytest.raises(ValueError):
        CAGrad(c=1.0)
    with pytest.raises(RuntimeError, match="simplex solve failed"):
        CAGrad(max_iterations=1).combine(
            [
                [torch.tensor([1.0, -0.2])],
                [torch.tensor([-0.4, 0.9])],
                [torch.tensor([0.1, -0.8])],
            ]
        )


def test_random_quadratic_gradients_solve_across_scales():
    rng = np.random.default_rng(108)
    for scale in (1e-8, 1.0, 1e6):
        for _ in range(20):
            gradient = torch.tensor(rng.normal(size=(3, 7)) * scale)
            combined, stats = CAGrad().combine([[row] for row in gradient])
            assert torch.isfinite(combined[0]).all()
            assert stats["cagrad_simplex_gap"] <= 2e-5
