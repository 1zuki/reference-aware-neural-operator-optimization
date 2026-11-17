"""Utilities for inspecting optimizer-transformed reference updates.

The training loop currently combines reference gradients before AdamW sees
them.  These helpers reconstruct the next AdamW proposal without mutating the
optimizer state so that raw-gradient and applied-update geometry can be
compared on the same batch.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch

Gradient = torch.Tensor | None


def _step_number(state: dict[str, Any]) -> int:
    value = state.get("step", 0)
    if torch.is_tensor(value):
        return int(value.detach().cpu().item())
    return int(value)


def _adamw_delta(
    parameter: torch.Tensor,
    gradient: Gradient,
    state: dict[str, Any],
    group: dict[str, Any],
) -> Gradient:
    if gradient is None:
        return None
    if bool(group.get("amsgrad", False)):
        raise ValueError("update geometry does not support amsgrad=True")

    beta1, beta2 = (float(value) for value in group["betas"])
    step = _step_number(state) + 1
    exp_avg = state.get("exp_avg", torch.zeros_like(parameter))
    exp_avg_sq = state.get("exp_avg_sq", torch.zeros_like(parameter))
    if torch.is_complex(parameter):
        parameter_view = torch.view_as_real(parameter)
        gradient_view = torch.view_as_real(gradient)
        exp_avg_view = torch.view_as_real(exp_avg)
        exp_avg_sq_view = torch.view_as_real(exp_avg_sq)
    else:
        parameter_view = parameter
        gradient_view = gradient
        exp_avg_view = exp_avg
        exp_avg_sq_view = exp_avg_sq

    next_exp_avg = beta1 * exp_avg_view + (1.0 - beta1) * gradient_view
    next_exp_avg_sq = beta2 * exp_avg_sq_view + (1.0 - beta2) * gradient_view.square()
    bias_correction1 = 1.0 - beta1**step
    bias_correction2 = 1.0 - beta2**step
    direction = (next_exp_avg / bias_correction1) / (
        (next_exp_avg_sq / bias_correction2).sqrt() + float(group["eps"])
    )
    delta = -float(group["lr"]) * (
        direction + float(group.get("weight_decay", 0.0)) * parameter_view
    )
    if torch.is_complex(parameter):
        return torch.view_as_complex(delta)
    return delta


def _mean_gradients(
    reference_gradients: Sequence[Sequence[Gradient]],
    parameter_count: int,
) -> list[Gradient]:
    mean: list[Gradient] = []
    reference_count = len(reference_gradients)
    for parameter_index in range(parameter_count):
        values = [
            gradients[parameter_index]
            for gradients in reference_gradients
            if gradients[parameter_index] is not None
        ]
        if not values:
            mean.append(None)
        else:
            mean.append(sum(values) / reference_count)
    return mean


def _parameter_group_map(optimizer: torch.optim.Optimizer) -> dict[int, dict[str, Any]]:
    mapping: dict[int, dict[str, Any]] = {}
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            mapping[id(parameter)] = group
    return mapping


def adamw_update_proposals(
    optimizer: torch.optim.Optimizer,
    parameters: Sequence[torch.nn.Parameter],
    reference_gradients: Sequence[Sequence[Gradient]],
    mean_gradients: Sequence[Gradient] | None = None,
) -> tuple[list[Gradient], list[list[Gradient]]]:
    """Return the baseline and per-reference next AdamW parameter deltas.

    The saved first and second moments are treated as read-only.  The baseline
    proposal uses the equal mean gradient that the ordinary trainer supplies
    to AdamW.  Each reference proposal uses that reference's gradient with the
    same saved optimizer state.  This is a diagnostic reconstruction, not an
    optimizer step.
    """

    if not reference_gradients:
        raise ValueError("reference_gradients must be non-empty")
    parameter_count = len(parameters)
    if parameter_count == 0:
        raise ValueError("parameters must be non-empty")
    if any(len(gradients) != parameter_count for gradients in reference_gradients):
        raise ValueError("every reference must provide one gradient per parameter")

    groups = _parameter_group_map(optimizer)
    if mean_gradients is None:
        mean_gradients = _mean_gradients(reference_gradients, parameter_count)
    elif len(mean_gradients) != parameter_count:
        raise ValueError("mean_gradients must contain one value per parameter")
    baseline: list[Gradient] = []
    per_reference: list[list[Gradient]] = [[] for _ in range(len(reference_gradients))]
    for parameter_index, parameter in enumerate(parameters):
        group = groups.get(id(parameter))
        if group is None:
            raise ValueError("parameter is not owned by the supplied optimizer")
        state = optimizer.state.get(parameter, {})
        baseline.append(
            _adamw_delta(parameter, mean_gradients[parameter_index], state, group)
        )
        for reference_index, gradients in enumerate(reference_gradients):
            per_reference[reference_index].append(
                _adamw_delta(parameter, gradients[parameter_index], state, group)
            )
    return baseline, per_reference


def tensor_dot(left: Sequence[Gradient], right: Sequence[Gradient]) -> float:
    """Compute a real inner product while handling complex FNO parameters."""

    total: torch.Tensor | None = None
    for left_value, right_value in zip(left, right):
        if left_value is None or right_value is None:
            continue
        value = (left_value.conj() * right_value).real.sum()
        total = value if total is None else total + value
    return 0.0 if total is None else float(total.detach().cpu())


def tensor_norm(values: Sequence[Gradient]) -> float:
    return tensor_dot(values, values) ** 0.5


def tensor_cosine(left: Sequence[Gradient], right: Sequence[Gradient]) -> float:
    left_norm = tensor_norm(left)
    right_norm = tensor_norm(right)
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return tensor_dot(left, right) / (left_norm * right_norm)


def pairwise_cosines(values: Sequence[Sequence[Gradient]]) -> list[list[float]]:
    return [[tensor_cosine(left, right) for right in values] for left in values]


def _subtract_scaled(
    left: Sequence[Gradient], right: Sequence[Gradient], scale: float
) -> list[Gradient]:
    result: list[Gradient] = []
    for left_value, right_value in zip(left, right):
        if left_value is None:
            result.append(None)
        elif right_value is None:
            result.append(left_value)
        else:
            result.append(left_value - scale * right_value)
    return result


@dataclass(frozen=True)
class SoftReferenceUpdateAlignment:
    """Bounded post-Adam correction for clearly harmful reference updates.

    The policy treats ``gradient dot update`` as a first-order loss change.
    It projects only when that change exceeds a cosine slack and caps the
    correction relative to the original AdamW update norm. A batch whose
    baseline update improves every reference is therefore left unchanged.
    """

    slack_cosine: float = 0.0
    max_correction_ratio: float = 0.25
    max_passes: int = 2
    eps: float = 1e-12

    def __post_init__(self) -> None:
        if self.slack_cosine < 0.0:
            raise ValueError("slack_cosine must be non-negative")
        if not 0.0 < self.max_correction_ratio <= 1.0:
            raise ValueError("max_correction_ratio must be in (0, 1]")
        if self.max_passes <= 0:
            raise ValueError("max_passes must be positive")
        if self.eps <= 0.0:
            raise ValueError("eps must be positive")

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> SoftReferenceUpdateAlignment:
        return cls(
            slack_cosine=float(config.get("slack_cosine", 0.0)),
            max_correction_ratio=float(config.get("max_correction_ratio", 0.25)),
            max_passes=int(config.get("max_passes", 2)),
            eps=float(config.get("eps", 1e-12)),
        )

    def apply(
        self,
        baseline_delta: Sequence[Gradient],
        reference_gradients: Sequence[Sequence[Gradient]],
    ) -> tuple[list[Gradient], dict[str, float]]:
        if not reference_gradients:
            raise ValueError("reference_gradients must be non-empty")
        if any(len(values) != len(baseline_delta) for values in reference_gradients):
            raise ValueError("gradient and update parameter counts must match")
        adjusted = [
            None if value is None else value.clone() for value in baseline_delta
        ]
        original_norm = tensor_norm(baseline_delta)
        gate_count = 0
        max_violation = 0.0
        reference_gate_counts = [0 for _ in reference_gradients]
        reference_max_violations = [0.0 for _ in reference_gradients]
        total_correction = [None for _ in baseline_delta]
        for _ in range(self.max_passes):
            changed = False
            for reference_index, gradients in enumerate(reference_gradients):
                gradient_norm = tensor_norm(gradients)
                update_norm = tensor_norm(adjusted)
                if gradient_norm <= self.eps or update_norm <= self.eps:
                    continue
                dot = tensor_dot(gradients, adjusted)
                allowed = self.slack_cosine * gradient_norm * update_norm
                violation = dot - allowed
                max_violation = max(max_violation, violation)
                reference_max_violations[reference_index] = max(
                    reference_max_violations[reference_index], violation
                )
                if violation <= 0.0:
                    continue
                coefficient = violation / max(
                    tensor_dot(gradients, gradients), self.eps
                )
                correction = [
                    None if value is None else coefficient * value
                    for value in gradients
                ]
                correction_norm = tensor_norm(correction)
                max_correction = self.max_correction_ratio * max(
                    original_norm, self.eps
                )
                if correction_norm > max_correction:
                    correction = [
                        None
                        if value is None
                        else value * (max_correction / correction_norm)
                        for value in correction
                    ]
                adjusted = _subtract_scaled(adjusted, correction, 1.0)
                accumulated: list[Gradient] = []
                for current, update in zip(total_correction, correction):
                    if current is None:
                        accumulated.append(update)
                    elif update is None:
                        accumulated.append(current)
                    else:
                        accumulated.append(current + update)
                total_correction = accumulated
                gate_count += 1
                reference_gate_counts[reference_index] += 1
                changed = True
            if not changed:
                break
        correction_ratio = tensor_norm(total_correction) / max(original_norm, self.eps)
        stats = {
            "reference_update_alignment_gate_count": float(gate_count),
            "reference_update_alignment_max_violation": float(max_violation),
            "reference_update_alignment_correction_ratio": float(correction_ratio),
        }
        stats.update(
            {
                f"reference_update_alignment_gate_count_{index}": float(value)
                for index, value in enumerate(reference_gate_counts)
            }
        )
        stats.update(
            {
                f"reference_update_alignment_max_violation_{index}": float(value)
                for index, value in enumerate(reference_max_violations)
            }
        )
        return adjusted, stats


def _blend_updates(
    baseline: Sequence[Gradient], candidate: Sequence[Gradient], fraction: float
) -> list[Gradient]:
    blended: list[Gradient] = []
    for baseline_value, candidate_value in zip(baseline, candidate):
        if baseline_value is None and candidate_value is None:
            blended.append(None)
        elif baseline_value is None:
            blended.append(fraction * candidate_value)
        elif candidate_value is None:
            blended.append((1.0 - fraction) * baseline_value)
        else:
            blended.append(
                (1.0 - fraction) * baseline_value + fraction * candidate_value
            )
    return blended


@dataclass(frozen=True)
class WorstReferenceProposalBlend:
    """Select a bounded Adam-space blend that improves the worst reference."""

    blend_fraction: float = 0.5
    min_improvement: float = 1e-8
    normalize_reference_change: bool = True
    max_reference_loss_ratio: float | None = None
    eps: float = 1e-12

    def __post_init__(self) -> None:
        if not 0.0 < self.blend_fraction <= 1.0:
            raise ValueError("blend_fraction must be in (0, 1]")
        if self.min_improvement < 0.0:
            raise ValueError("min_improvement must be non-negative")
        if self.max_reference_loss_ratio is not None and (
            self.max_reference_loss_ratio <= 1.0
        ):
            raise ValueError("max_reference_loss_ratio must be greater than 1")
        if self.eps <= 0.0:
            raise ValueError("eps must be positive")

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> WorstReferenceProposalBlend:
        return cls(
            blend_fraction=float(config.get("blend_fraction", 0.5)),
            min_improvement=float(config.get("min_improvement", 1e-8)),
            normalize_reference_change=bool(
                config.get("normalize_reference_change", True)
            ),
            max_reference_loss_ratio=(
                float(config["max_reference_loss_ratio"])
                if config.get("max_reference_loss_ratio") is not None
                else None
            ),
            eps=float(config.get("eps", 1e-12)),
        )

    def _score(
        self,
        reference_gradients: Sequence[Sequence[Gradient]],
        update: Sequence[Gradient],
    ) -> tuple[float, float]:
        changes = [
            tensor_dot(gradients, update)
            if not self.normalize_reference_change
            else tensor_dot(gradients, update) / max(tensor_norm(gradients), self.eps)
            for gradients in reference_gradients
        ]
        return max(changes), sum(changes) / len(changes)

    def apply(
        self,
        baseline_delta: Sequence[Gradient],
        reference_deltas: Sequence[Sequence[Gradient]],
        reference_gradients: Sequence[Sequence[Gradient]],
        reference_losses: Sequence[float] | None = None,
    ) -> tuple[list[Gradient], dict[str, float]]:
        if not reference_deltas or not reference_gradients:
            raise ValueError(
                "proposal blending requires reference proposals and gradients"
            )
        if len(reference_deltas) != len(reference_gradients):
            raise ValueError("proposal and gradient reference counts must match")
        loss_ratio = 1.0
        if self.max_reference_loss_ratio is not None:
            if reference_losses is None or not reference_losses:
                raise ValueError(
                    "loss-gated proposal blending requires reference losses"
                )
            values = [float(value) for value in reference_losses]
            if any(value < 0.0 for value in values):
                raise ValueError("reference losses must be non-negative")
            loss_ratio = max(values) / max(min(values), self.eps)
            if loss_ratio > self.max_reference_loss_ratio:
                baseline_worst, baseline_mean = self._score(
                    reference_gradients, baseline_delta
                )
                return [
                    None if value is None else value.clone()
                    for value in baseline_delta
                ], {
                    "reference_proposal_blend_gate": 0.0,
                    "reference_proposal_blend_selected_reference": -1.0,
                    "reference_proposal_blend_baseline_worst_change": float(
                        baseline_worst
                    ),
                    "reference_proposal_blend_selected_worst_change": float(
                        baseline_worst
                    ),
                    "reference_proposal_blend_baseline_mean_change": float(
                        baseline_mean
                    ),
                    "reference_proposal_blend_selected_mean_change": float(
                        baseline_mean
                    ),
                    "reference_proposal_blend_loss_ratio": float(loss_ratio),
                    "reference_proposal_blend_loss_gate": 0.0,
                }
        baseline_worst, baseline_mean = self._score(reference_gradients, baseline_delta)
        selected = [
            None if value is None else value.clone() for value in baseline_delta
        ]
        selected_index = -1
        selected_worst = baseline_worst
        selected_mean = baseline_mean
        for reference_index, reference_delta in enumerate(reference_deltas):
            candidate = _blend_updates(
                baseline_delta, reference_delta, self.blend_fraction
            )
            candidate_worst, candidate_mean = self._score(
                reference_gradients, candidate
            )
            if candidate_worst < selected_worst - self.min_improvement:
                selected = candidate
                selected_index = reference_index
                selected_worst = candidate_worst
                selected_mean = candidate_mean
        return selected, {
            "reference_proposal_blend_gate": float(selected_index >= 0),
            "reference_proposal_blend_selected_reference": float(selected_index),
            "reference_proposal_blend_baseline_worst_change": float(baseline_worst),
            "reference_proposal_blend_selected_worst_change": float(selected_worst),
            "reference_proposal_blend_baseline_mean_change": float(baseline_mean),
            "reference_proposal_blend_selected_mean_change": float(selected_mean),
            "reference_proposal_blend_loss_ratio": float(loss_ratio),
            "reference_proposal_blend_loss_gate": 1.0,
        }


@dataclass(frozen=True)
class FiniteStepWorstReferenceProposalBlend:
    """Select a bounded Adam-space proposal using exact batch losses.

    The first-order proposal blend is cheap but can mis-rank candidates when
    curvature is material. This policy keeps the same candidate family and
    evaluates each candidate after a temporary parameter update before the
    optimizer state is committed.
    """

    blend_fraction: float = 0.5
    min_improvement: float = 1e-8
    normalize_reference_change: bool = True
    eps: float = 1e-12

    def __post_init__(self) -> None:
        if not 0.0 < self.blend_fraction <= 1.0:
            raise ValueError("blend_fraction must be in (0, 1]")
        if self.min_improvement < 0.0:
            raise ValueError("min_improvement must be non-negative")
        if self.eps <= 0.0:
            raise ValueError("eps must be positive")

    @classmethod
    def from_config(
        cls, config: dict[str, Any]
    ) -> FiniteStepWorstReferenceProposalBlend:
        return cls(
            blend_fraction=float(config.get("blend_fraction", 0.5)),
            min_improvement=float(config.get("min_improvement", 1e-8)),
            normalize_reference_change=bool(
                config.get("normalize_reference_change", True)
            ),
            eps=float(config.get("eps", 1e-12)),
        )

    def candidate_updates(
        self,
        baseline_delta: Sequence[Gradient],
        reference_deltas: Sequence[Sequence[Gradient]],
    ) -> list[list[Gradient]]:
        if not reference_deltas:
            raise ValueError(
                "finite-step proposal blending requires reference proposals"
            )
        return [
            [None if value is None else value.clone() for value in baseline_delta],
            *[
                _blend_updates(baseline_delta, reference_delta, self.blend_fraction)
                for reference_delta in reference_deltas
            ],
        ]

    def select(
        self,
        candidates: Sequence[Sequence[Gradient]],
        candidate_losses: Sequence[Sequence[float]],
        current_losses: Sequence[float],
        reference_scales: Sequence[float],
    ) -> tuple[list[Gradient], dict[str, float]]:
        if not candidates or len(candidates) != len(candidate_losses):
            raise ValueError(
                "candidate updates and losses must have matching non-empty lengths"
            )
        if any(not losses for losses in candidate_losses):
            raise ValueError("each finite-step candidate must provide reference losses")
        if len(current_losses) != len(reference_scales) or not current_losses:
            raise ValueError("current losses and reference scales must match")
        if any(len(losses) != len(current_losses) for losses in candidate_losses):
            raise ValueError(
                "candidate loss reference counts must match current losses"
            )
        changes = []
        for losses in candidate_losses:
            values = []
            for loss, current, scale in zip(losses, current_losses, reference_scales):
                denominator = max(float(scale), self.eps)
                delta = float(loss) - float(current)
                values.append(
                    delta / denominator if self.normalize_reference_change else delta
                )
            changes.append(values)
        worst_changes = [max(values) for values in changes]
        baseline_worst = worst_changes[0]
        selected_index = min(range(len(worst_changes)), key=worst_changes.__getitem__)
        if (
            selected_index == 0
            or worst_changes[selected_index] >= baseline_worst - self.min_improvement
        ):
            selected_index = 0
        selected = [
            None if value is None else value.clone()
            for value in candidates[selected_index]
        ]
        return selected, {
            "reference_finite_step_gate": float(selected_index > 0),
            "reference_finite_step_selected_reference": float(selected_index - 1),
            "reference_finite_step_baseline_worst_change": float(baseline_worst),
            "reference_finite_step_selected_worst_change": float(
                worst_changes[selected_index]
            ),
            "reference_finite_step_improvement": float(
                baseline_worst - worst_changes[selected_index]
            ),
            "reference_finite_step_candidate_count": float(len(candidates)),
            "reference_finite_step_extra_forward_passes": float(len(candidates)),
        }


@dataclass(frozen=True)
class HorizonAwareFiniteStepWorstReferenceProposalBlend:
    """Select Adam-space proposals using normalized reference-horizon changes."""

    blend_fraction: float = 0.5
    min_improvement: float = 1e-8
    eps: float = 1e-12

    def __post_init__(self) -> None:
        if not 0.0 < self.blend_fraction <= 1.0:
            raise ValueError("blend_fraction must be in (0, 1]")
        if self.min_improvement < 0.0:
            raise ValueError("min_improvement must be non-negative")
        if self.eps <= 0.0:
            raise ValueError("eps must be positive")

    @classmethod
    def from_config(
        cls, config: dict[str, Any]
    ) -> HorizonAwareFiniteStepWorstReferenceProposalBlend:
        return cls(
            blend_fraction=float(config.get("blend_fraction", 0.5)),
            min_improvement=float(config.get("min_improvement", 1e-8)),
            eps=float(config.get("eps", 1e-12)),
        )

    def candidate_updates(
        self,
        baseline_delta: Sequence[Gradient],
        reference_deltas: Sequence[Sequence[Gradient]],
    ) -> list[list[Gradient]]:
        if not reference_deltas:
            raise ValueError(
                "horizon-aware proposal blending requires reference proposals"
            )
        return [
            [None if value is None else value.clone() for value in baseline_delta],
            *[
                _blend_updates(baseline_delta, reference_delta, self.blend_fraction)
                for reference_delta in reference_deltas
            ],
        ]

    def select(
        self,
        candidates: Sequence[Sequence[Gradient]],
        candidate_losses: Sequence[Sequence[Sequence[float]]],
        current_losses: Sequence[Sequence[float]],
    ) -> tuple[list[Gradient], dict[str, float]]:
        if not candidates or len(candidates) != len(candidate_losses):
            raise ValueError("candidate updates and losses must match")
        if not current_losses or any(not values for values in current_losses):
            raise ValueError("current horizon losses must be non-empty")
        if any(len(values) != len(current_losses) for values in candidate_losses):
            raise ValueError("candidate reference counts must match current losses")
        scores: list[float] = []
        for losses in candidate_losses:
            if any(
                len(values) != len(current_losses[index])
                for index, values in enumerate(losses)
            ):
                raise ValueError("candidate horizon counts must match current losses")
            changes = []
            for reference_index, values in enumerate(losses):
                for value, current in zip(values, current_losses[reference_index]):
                    changes.append(
                        (float(value) - float(current)) / max(float(current), self.eps)
                    )
            scores.append(max(changes))
        baseline_score = scores[0]
        selected_index = min(range(len(scores)), key=scores.__getitem__)
        if (
            selected_index == 0
            or scores[selected_index] >= baseline_score - self.min_improvement
        ):
            selected_index = 0
        selected = [
            None if value is None else value.clone()
            for value in candidates[selected_index]
        ]
        return selected, {
            "reference_horizon_finite_step_gate": float(selected_index > 0),
            "reference_horizon_finite_step_selected_reference": float(
                selected_index - 1
            ),
            "reference_horizon_finite_step_baseline_worst_change": float(
                baseline_score
            ),
            "reference_horizon_finite_step_selected_worst_change": float(
                scores[selected_index]
            ),
            "reference_horizon_finite_step_improvement": float(
                baseline_score - scores[selected_index]
            ),
            "reference_horizon_finite_step_candidate_count": float(len(candidates)),
            "reference_horizon_finite_step_extra_forward_passes": float(
                len(candidates)
            ),
        }


class ReferenceAwareAdamW(torch.optim.AdamW):
    """AdamW with an optional post-transform reference update policy."""

    @torch.no_grad()
    def step_with_reference_gradients(
        self,
        reference_gradients: Sequence[Sequence[Gradient]],
        *,
        mean_gradients: Sequence[Gradient] | None = None,
        policy: (
            SoftReferenceUpdateAlignment
            | WorstReferenceProposalBlend
            | FiniteStepWorstReferenceProposalBlend
            | HorizonAwareFiniteStepWorstReferenceProposalBlend
        ),
        exact_loss_evaluator: Callable[[Sequence[Sequence[Gradient]]], Sequence[Any]]
        | None = None,
        current_reference_losses: Sequence[Any] | None = None,
    ) -> dict[str, float]:
        self._opt_called = True
        parameters = [
            parameter
            for group in self.param_groups
            for parameter in group["params"]
            if parameter.requires_grad
        ]
        baseline, reference_deltas = adamw_update_proposals(
            self,
            parameters,
            reference_gradients,
            mean_gradients=mean_gradients,
        )
        if isinstance(policy, SoftReferenceUpdateAlignment):
            adjusted, stats = policy.apply(baseline, reference_gradients)
        elif isinstance(policy, FiniteStepWorstReferenceProposalBlend):
            if exact_loss_evaluator is None:
                raise ValueError(
                    "finite-step proposal policy requires an exact loss evaluator"
                )
            if current_reference_losses is None:
                raise ValueError(
                    "finite-step proposal policy requires current reference losses"
                )
            candidates = policy.candidate_updates(baseline, reference_deltas)
            adjusted, stats = policy.select(
                candidates,
                exact_loss_evaluator(candidates),
                current_reference_losses,
                [tensor_norm(gradients) for gradients in reference_gradients],
            )
        elif isinstance(policy, HorizonAwareFiniteStepWorstReferenceProposalBlend):
            if exact_loss_evaluator is None or current_reference_losses is None:
                raise ValueError(
                    "horizon-aware finite-step policy requires an exact loss evaluator"
                    " and current losses"
                )
            candidates = policy.candidate_updates(baseline, reference_deltas)
            adjusted, stats = policy.select(
                candidates,
                exact_loss_evaluator(candidates),
                current_reference_losses,
            )
        else:
            adjusted, stats = policy.apply(
                baseline,
                reference_deltas,
                reference_gradients,
                reference_losses=current_reference_losses,
            )
        mean_values = mean_gradients or _mean_gradients(
            reference_gradients, len(parameters)
        )
        parameter_groups = _parameter_group_map(self)
        for parameter, gradient, delta in zip(parameters, mean_values, adjusted):
            if gradient is None:
                continue
            group = parameter_groups[id(parameter)]
            if bool(group.get("maximize", False)):
                gradient = -gradient
            state = self.state[parameter]
            if not state:
                state["step"] = torch.zeros((), device=parameter.device)
                state["exp_avg"] = torch.zeros_like(parameter)
                state["exp_avg_sq"] = torch.zeros_like(parameter)
            state["step"].add_(1)
            exp_avg = state["exp_avg"]
            exp_avg_sq = state["exp_avg_sq"]
            if torch.is_complex(parameter):
                gradient = torch.view_as_real(gradient)
                exp_avg = torch.view_as_real(exp_avg)
                exp_avg_sq = torch.view_as_real(exp_avg_sq)
            exp_avg.mul_(group["betas"][0]).add_(
                gradient, alpha=1.0 - group["betas"][0]
            )
            exp_avg_sq.mul_(group["betas"][1]).addcmul_(
                gradient, gradient, value=1.0 - group["betas"][1]
            )
            if delta is not None:
                parameter.add_(delta)
        return stats
