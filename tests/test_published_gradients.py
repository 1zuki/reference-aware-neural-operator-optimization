from __future__ import annotations

import copy
import itertools
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from src.training.cagrad import CAGrad
from src.training.published_gradients import ConFIG, MAdam, PCGrad, pack_gradients


def test_pinned_official_implementation_oracles():
    fixture = json.loads(
        (
            Path(__file__).parent / "fixtures/published_optimizer_oracles.json"
        ).read_text()
    )
    for case in fixture["config"]:
        gradients = torch.tensor(case["gradients"])
        actual, _ = ConFIG(reduction="sum").combine([[g] for g in gradients])
        torch.testing.assert_close(
            actual[0],
            torch.tensor(case["expected_sum_direction"]),
            rtol=2e-5,
            atol=2e-6,
        )
    policy = MAdam(CAGrad(c=0))
    for case in fixture["madam_full_pair_uniform"]:
        actual, _ = policy.combine([[g] for g in torch.tensor(case["gradients"])])
        torch.testing.assert_close(
            actual[0],
            torch.tensor(case["expected_preconditioned_mean"]),
            rtol=2e-6,
            atol=1e-7,
        )


def test_pcgrad_matches_independent_sequential_projection():
    g = np.array([[1.0, -2.0, 0.5], [-2.0, 1.0, 0.2], [0.3, 0.1, 1.0]])
    rng = torch.Generator().manual_seed(81)
    expected = g.copy()
    for i in range(3):
        others = [j for j in range(3) if j != i]
        for position in torch.randperm(2, generator=rng).tolist():
            j = others[position]
            expected[i] -= min(expected[i] @ g[j], 0) / (g[j] @ g[j]) * g[j]
    result, _ = PCGrad(81).combine([[torch.tensor(row)] for row in g])
    np.testing.assert_allclose(result[0], expected.mean(0), atol=1e-12)


@pytest.mark.parametrize("reduction", ["sum", "mean"])
def test_config_matches_parameter_space_pseudoinverse(reduction):
    rng = np.random.default_rng(91)
    for _ in range(8):
        g = rng.normal(size=(3, 11))
        units = g / np.linalg.norm(g, axis=1, keepdims=True)
        direction = np.linalg.pinv(units) @ np.ones(3)
        unit = direction / np.linalg.norm(direction)
        expected = unit * np.sum(g @ unit) / (3 if reduction == "mean" else 1)
        result, stats = ConFIG(reduction).combine([[torch.tensor(row)] for row in g])
        np.testing.assert_allclose(result[0], expected, atol=1e-10)
        assert stats["config_conflicting_tasks"] == 0


@pytest.mark.parametrize("policy", [lambda: PCGrad(2), ConFIG, lambda: MAdam(CAGrad())])
def test_complex_and_unused_parameters_match_real_coordinates(policy):
    values = torch.tensor(
        [[1 + 2j, -1j], [-0.2 + 1j, 0.4j], [1 - 0.5j, 1 + 0.3j]], dtype=torch.complex128
    )
    complex_rows = [[r, None] for r in values]
    real_rows = [[torch.view_as_real(r).reshape(-1), None] for r in values]
    a, _ = policy().combine(complex_rows)
    b, _ = policy().combine(real_rows)
    torch.testing.assert_close(torch.view_as_real(a[0]).flatten(), b[0])
    assert a[1] is None


def test_madam_matches_full_cross_fisher_equations_without_bias_correction():
    policy = MAdam(CAGrad(c=0), beta=0.5, eps_damp=1e-8)
    bank = {}
    g = torch.tensor([[1.0, -0.2], [-0.3, 2.0], [0.5, 0.4]], dtype=torch.float64)
    for step in range(1, 5):
        rows = g * step
        for i, j in itertools.combinations_with_replacement(range(3), 2):
            bank[i, j] = (
                0.5 * bank.get((i, j), torch.zeros(2)) + 0.5 * rows[i] * rows[j]
            )
        curvature = sum((1 if i == j else 2) * x / 9 for (i, j), x in bank.items())
        alpha = min(1.0, step / 2)
        denominator = alpha * (curvature.clamp_min(0) + 1e-8).sqrt() + 1 - alpha
        actual, _ = policy.combine([[row] for row in rows])
        torch.testing.assert_close(actual[0], rows.mean(0) / denominator)


@pytest.mark.parametrize(
    "policy", [lambda: PCGrad(12), ConFIG, lambda: MAdam(CAGrad())]
)
def test_zero_rank_deficient_nonfinite_and_state_replay(policy):
    p = policy()
    for values in (
        torch.zeros(3, 2),
        torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 0.0]]),
    ):
        result, _ = p.combine([[g] for g in values])
        assert torch.isfinite(result[0]).all()
    p = policy()
    g = [
        [torch.tensor([1.0, -2.0])],
        [torch.tensor([-0.4, 1.0])],
        [torch.tensor([0.1, 0.3])],
    ]
    p.combine(g)
    state = copy.deepcopy(p.state_dict())
    expected, _ = p.combine(g)
    q = policy()
    q.load_state_dict(state)
    actual, _ = q.combine(g)
    torch.testing.assert_close(actual[0], expected[0], rtol=0, atol=0)
    with pytest.raises(FloatingPointError):
        q.combine([[torch.tensor([float("nan")])], [torch.ones(1)]])


def test_invalid_gradient_rosters_are_rejected():
    with pytest.raises(ValueError):
        pack_gradients([[None], [None]])
    with pytest.raises(ValueError):
        pack_gradients([[torch.ones(2)], [torch.ones(3)]])
