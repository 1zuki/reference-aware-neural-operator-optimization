from __future__ import annotations

import pytest
import torch

from scripts.run_update_alignment_pilot import _merge_results
from src.training.update_geometry import (
    FiniteStepWorstReferenceProposalBlend,
    HorizonAwareFiniteStepWorstReferenceProposalBlend,
    ReferenceAwareAdamW,
    SoftReferenceUpdateAlignment,
    WorstReferenceProposalBlend,
    adamw_update_proposals,
    pairwise_cosines,
    tensor_dot,
)


def _optimizer_with_state(parameter: torch.nn.Parameter) -> torch.optim.AdamW:
    optimizer = torch.optim.AdamW(
        [parameter], lr=0.1, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.01
    )
    optimizer.state[parameter] = {
        "step": torch.tensor(3.0),
        "exp_avg": torch.tensor([0.2, -0.1]),
        "exp_avg_sq": torch.tensor([0.04, 0.09]),
    }
    return optimizer


def test_adamw_proposal_matches_the_next_optimizer_step():
    parameter = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
    optimizer = _optimizer_with_state(parameter)
    gradient = [torch.tensor([0.3, -0.4])]

    baseline, per_reference = adamw_update_proposals(optimizer, [parameter], [gradient])

    before = parameter.detach().clone()
    parameter.grad = gradient[0].clone()
    optimizer.step()

    assert torch.allclose(parameter - before, baseline[0], atol=1e-7, rtol=1e-6)
    assert torch.allclose(per_reference[0][0], baseline[0])


def test_adamw_proposal_handles_complex_parameters():
    parameter = torch.nn.Parameter(torch.tensor([1.0 + 0.5j, -2.0 + 0.25j]))
    optimizer = torch.optim.AdamW(
        [parameter], lr=0.1, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.01
    )
    optimizer.state[parameter] = {
        "step": torch.tensor(3.0),
        "exp_avg": torch.tensor([0.2 + 0.1j, -0.1 + 0.2j]),
        "exp_avg_sq": torch.tensor([0.04 + 0.01j, 0.09 + 0.02j]),
    }
    gradient = [torch.tensor([0.3 - 0.2j, -0.4 + 0.1j])]

    baseline, _ = adamw_update_proposals(optimizer, [parameter], [gradient])
    before = parameter.detach().clone()
    parameter.grad = gradient[0].clone()
    optimizer.step()

    assert torch.allclose(parameter - before, baseline[0], atol=1e-7, rtol=1e-6)


def test_mean_proposal_divides_by_all_references_when_a_gradient_is_unused():
    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = torch.optim.AdamW([parameter], lr=0.1)
    baseline, _ = adamw_update_proposals(
        optimizer,
        [parameter],
        [[torch.tensor([1.0])], [None], [torch.tensor([2.0])]],
    )
    expected, _ = adamw_update_proposals(
        optimizer, [parameter], [[torch.tensor([1.0])], [torch.tensor([1.0])]]
    )
    assert torch.allclose(baseline[0], expected[0])


def test_geometry_helpers_use_real_inner_products():
    left = [torch.tensor([1.0 + 1.0j])]
    right = [torch.tensor([-1.0 - 1.0j])]
    assert tensor_dot(left, right) == -2.0
    matrix = pairwise_cosines([left, right])
    assert matrix[0][0] == pytest.approx(1.0)
    assert matrix[0][1] == pytest.approx(-1.0)


def test_soft_alignment_leaves_safe_update_unchanged():
    policy = SoftReferenceUpdateAlignment(slack_cosine=0.0, max_correction_ratio=1.0)
    baseline = [torch.tensor([-0.1])]
    adjusted, stats = policy.apply(baseline, [[torch.tensor([1.0])]])

    assert torch.equal(adjusted[0], baseline[0])
    assert stats["reference_update_alignment_gate_count"] == 0.0


def test_soft_alignment_corrects_harmful_update_with_a_bounded_projection():
    policy = SoftReferenceUpdateAlignment(slack_cosine=0.0, max_correction_ratio=1.0)
    baseline = [torch.tensor([0.1])]
    adjusted, stats = policy.apply(baseline, [[torch.tensor([1.0])]])

    assert torch.allclose(adjusted[0], torch.tensor([0.0]))
    assert stats["reference_update_alignment_gate_count"] == 1.0
    assert stats["reference_update_alignment_gate_count_0"] == 1.0


def test_reference_aware_adamw_matches_adamw_when_policy_is_inactive():
    reference_parameter = torch.nn.Parameter(torch.tensor([1.0, -2.0]))
    standard_parameter = torch.nn.Parameter(reference_parameter.detach().clone())
    reference_optimizer = ReferenceAwareAdamW(
        [reference_parameter], lr=0.1, weight_decay=0.01
    )
    standard_optimizer = torch.optim.AdamW(
        [standard_parameter], lr=0.1, weight_decay=0.01
    )
    gradient = torch.tensor([0.3, -0.4])
    policy = SoftReferenceUpdateAlignment(slack_cosine=1.0)

    reference_optimizer.step_with_reference_gradients(
        [[gradient]], mean_gradients=[gradient], policy=policy
    )
    standard_parameter.grad = gradient.clone()
    standard_optimizer.step()

    assert torch.allclose(reference_parameter, standard_parameter, atol=1e-7, rtol=1e-6)


def test_reference_aware_adamw_can_reject_a_harmful_reference_proposal():
    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer = ReferenceAwareAdamW([parameter], lr=0.1)
    policy = SoftReferenceUpdateAlignment(slack_cosine=0.0, max_correction_ratio=1.0)

    stats = optimizer.step_with_reference_gradients(
        [[torch.tensor([1.0])]],
        mean_gradients=[torch.tensor([-1.0])],
        policy=policy,
    )

    assert torch.allclose(parameter, torch.tensor([1.0]))
    assert stats["reference_update_alignment_gate_count"] == 1.0


def test_worst_reference_proposal_blend_selects_a_better_adam_space_update():
    policy = WorstReferenceProposalBlend(blend_fraction=0.5)
    baseline = [torch.tensor([-0.1])]
    reference_deltas = [[torch.tensor([-0.3])], [torch.tensor([0.1])]]
    gradients = [[torch.tensor([1.0])], [torch.tensor([1.0])]]

    selected, stats = policy.apply(baseline, reference_deltas, gradients)

    assert torch.allclose(selected[0], torch.tensor([-0.2]))
    assert stats["reference_proposal_blend_gate"] == 1.0
    assert stats["reference_proposal_blend_selected_reference"] == 0.0


def test_worst_reference_proposal_blend_keeps_baseline_without_improvement():
    policy = WorstReferenceProposalBlend(blend_fraction=0.5)
    baseline = [torch.tensor([-0.1])]
    reference_deltas = [[torch.tensor([0.1])]]
    gradients = [[torch.tensor([1.0])]]

    selected, stats = policy.apply(baseline, reference_deltas, gradients)

    assert torch.equal(selected[0], baseline[0])
    assert stats["reference_proposal_blend_gate"] == 0.0


def test_worst_reference_proposal_blend_can_score_absolute_loss_change():
    policy = WorstReferenceProposalBlend(
        blend_fraction=0.5, normalize_reference_change=False
    )
    baseline = [torch.tensor([-0.1])]
    reference_deltas = [[torch.tensor([-0.2])], [torch.tensor([-0.3])]]
    gradients = [[torch.tensor([2.0])], [torch.tensor([1.0])]]

    selected, stats = policy.apply(baseline, reference_deltas, gradients)

    assert torch.allclose(selected[0], torch.tensor([-0.2]))
    assert stats["reference_proposal_blend_gate"] == 1.0


def test_loss_gated_proposal_blend_blocks_high_reference_loss_ratio():
    policy = WorstReferenceProposalBlend(
        blend_fraction=0.5,
        max_reference_loss_ratio=1.25,
    )
    baseline = [torch.tensor([-0.1])]
    reference_deltas = [[torch.tensor([-0.3])], [torch.tensor([0.1])]]
    gradients = [[torch.tensor([1.0])], [torch.tensor([1.0])]]

    selected, stats = policy.apply(
        baseline,
        reference_deltas,
        gradients,
        reference_losses=[1.0, 2.0],
    )

    assert torch.equal(selected[0], baseline[0])
    assert stats["reference_proposal_blend_loss_gate"] == 0.0
    assert stats["reference_proposal_blend_loss_ratio"] == 2.0


def test_finite_step_proposal_blend_selects_exact_worst_loss_candidate():
    policy = FiniteStepWorstReferenceProposalBlend(blend_fraction=0.5)
    baseline = [torch.tensor([-0.1])]
    reference_deltas = [[torch.tensor([-0.3])], [torch.tensor([-0.2])]]
    candidates = policy.candidate_updates(baseline, reference_deltas)

    selected, stats = policy.select(
        candidates,
        [[1.0, 1.0], [0.9, 1.1], [0.8, 0.7]],
        [1.0, 1.0],
        [1.0, 1.0],
    )

    assert torch.allclose(selected[0], torch.tensor([-0.15]))
    assert stats["reference_finite_step_gate"] == 1.0
    assert stats["reference_finite_step_selected_reference"] == 1.0
    assert stats["reference_finite_step_extra_forward_passes"] == 3.0


def test_horizon_aware_proposal_blend_selects_normalized_horizon_candidate():
    policy = HorizonAwareFiniteStepWorstReferenceProposalBlend(blend_fraction=0.5)
    baseline = [torch.tensor([-0.1])]
    reference_deltas = [[torch.tensor([-0.3])], [torch.tensor([-0.2])]]
    candidates = policy.candidate_updates(baseline, reference_deltas)

    selected, stats = policy.select(
        candidates,
        [
            [[1.0, 1.0], [1.0, 1.0]],
            [[0.9, 1.1], [0.9, 1.1]],
            [[0.8, 0.7], [0.8, 0.7]],
        ],
        [[1.0, 1.0], [1.0, 1.0]],
    )

    assert torch.allclose(selected[0], torch.tensor([-0.15]))
    assert stats["reference_horizon_finite_step_gate"] == 1.0
    assert stats["reference_horizon_finite_step_selected_reference"] == 1.0


def test_update_alignment_pilot_merges_incremental_seed_results():
    previous = [{"condition": "proposal_blend", "seed": 18, "value": "old"}]
    current = [{"condition": "proposal_blend", "seed": 36, "value": "new"}]

    merged = _merge_results(previous, current)

    assert [(row["condition"], row["seed"]) for row in merged] == [
        ("proposal_blend", 18),
        ("proposal_blend", 36),
    ]
