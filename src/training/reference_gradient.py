from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import torch

Gradient = torch.Tensor | None


def _squared_norm(gradient: Gradient) -> torch.Tensor | None:
    if gradient is None:
        return None
    return gradient.abs().square().sum().real


@dataclass
class ReferenceGradientBalancer:
    """Bounded, gated inverse-gradient balancing for matched references.

    The base objective remains the equal mean of the reference losses. The
    balancer only changes the transient update when reference gradient norms
    are imbalanced or their normalized directions have low alignment.
    """

    norm_ratio_threshold: float = 1.5
    alignment_threshold: float = 0.2
    exponent: float = 1.0
    min_weight: float = 0.5
    max_weight: float = 2.0
    loss_weight_exponent: float = 0.0
    loss_min_weight: float = 0.75
    loss_max_weight: float = 1.5
    ema_decay: float = 0.9
    eps: float = 1e-12
    _ema_weights: torch.Tensor | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.norm_ratio_threshold < 1.0:
            raise ValueError("norm_ratio_threshold must be at least 1")
        if not -1.0 <= self.alignment_threshold <= 1.0:
            raise ValueError("alignment_threshold must be in [-1, 1]")
        if self.exponent < 0.0:
            raise ValueError("exponent must be non-negative")
        if not 0.0 < self.min_weight <= self.max_weight:
            raise ValueError("weight bounds must be positive and ordered")
        if self.loss_weight_exponent < 0.0:
            raise ValueError("loss_weight_exponent must be non-negative")
        if not 0.0 < self.loss_min_weight <= self.loss_max_weight:
            raise ValueError("loss weight bounds must be positive and ordered")
        if not 0.0 <= self.ema_decay < 1.0:
            raise ValueError("ema_decay must be in [0, 1)")
        if self.eps <= 0.0:
            raise ValueError("eps must be positive")

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> ReferenceGradientBalancer:
        return cls(
            norm_ratio_threshold=float(config.get("norm_ratio_threshold", 1.5)),
            alignment_threshold=float(config.get("alignment_threshold", 0.2)),
            exponent=float(config.get("exponent", 1.0)),
            min_weight=float(config.get("min_weight", 0.5)),
            max_weight=float(config.get("max_weight", 2.0)),
            loss_weight_exponent=float(config.get("loss_weight_exponent", 0.0)),
            loss_min_weight=float(config.get("loss_min_weight", 0.75)),
            loss_max_weight=float(config.get("loss_max_weight", 1.5)),
            ema_decay=float(config.get("ema_decay", 0.9)),
            eps=float(config.get("eps", 1e-12)),
        )

    def combine(
        self,
        reference_gradients: Sequence[Sequence[Gradient]],
        reference_losses: Sequence[torch.Tensor | float] | None = None,
    ) -> tuple[list[Gradient], dict[str, float]]:
        if not reference_gradients:
            raise ValueError("reference_gradients must be non-empty")
        parameter_count = len(reference_gradients[0])
        if parameter_count == 0:
            raise ValueError("reference gradients must contain parameters")
        if any(len(gradients) != parameter_count for gradients in reference_gradients):
            raise ValueError(
                "all reference gradients must have the same parameter count"
            )
        if reference_losses is not None and len(reference_losses) != len(
            reference_gradients
        ):
            raise ValueError("reference_losses must match reference_gradients")

        device = next(
            (
                gradient.device
                for gradients in reference_gradients
                for gradient in gradients
                if gradient is not None
            ),
            None,
        )
        if device is None:
            raise ValueError("reference gradients cannot all be None")

        norms = torch.stack(
            [
                torch.sqrt(
                    sum(
                        (
                            _squared_norm(gradient)
                            for gradient in gradients
                            if gradient is not None
                        ),
                        torch.zeros((), device=device),
                    )
                )
                for gradients in reference_gradients
            ]
        ).to(dtype=torch.float32)
        if not bool(torch.isfinite(norms).all().item()):
            raise FloatingPointError("Non-finite reference gradient norm")
        normalized = []
        for gradients, norm in zip(reference_gradients, norms):
            scale = norm.clamp_min(self.eps)
            normalized.append(
                [
                    None if gradient is None else gradient / scale
                    for gradient in gradients
                ]
            )

        # Compute alignment without constructing a flattened parameter vector.
        mean_normalized_squared = torch.zeros((), device=device)
        for parameter_index in range(parameter_count):
            values = [
                gradients[parameter_index]
                for gradients in normalized
                if gradients[parameter_index] is not None
            ]
            if values:
                mean_value = torch.stack(values).sum(dim=0) / len(normalized)
                mean_normalized_squared = (
                    mean_normalized_squared + mean_value.abs().square().sum().real
                )
        alignment = float((2.0 * mean_normalized_squared - 1.0).detach().cpu())
        norm_ratio = float(
            (norms.max() / norms.clamp_min(self.eps).min()).detach().cpu()
        )
        gated = (
            norm_ratio >= self.norm_ratio_threshold
            or alignment <= self.alignment_threshold
        )

        mean_norm = norms.mean()
        raw_weights = (mean_norm / norms.clamp_min(self.eps)).pow(self.exponent)
        raw_weights = raw_weights.clamp(self.min_weight, self.max_weight)
        if reference_losses is None:
            loss_weights = torch.ones_like(raw_weights)
        else:
            losses = torch.stack(
                [
                    torch.as_tensor(value, device=device, dtype=torch.float32)
                    for value in reference_losses
                ]
            )
            if not bool(torch.isfinite(losses).all().item()):
                raise FloatingPointError("Non-finite reference loss")
            mean_loss = losses.mean().clamp_min(self.eps)
            loss_weights = (losses / mean_loss).pow(self.loss_weight_exponent)
            loss_weights = loss_weights.clamp(
                self.loss_min_weight, self.loss_max_weight
            )
        raw_weights = raw_weights * loss_weights
        cpu_weights = raw_weights.detach().cpu()
        if self._ema_weights is None or self._ema_weights.shape != cpu_weights.shape:
            self._ema_weights = cpu_weights
        else:
            self._ema_weights = (
                self.ema_decay * self._ema_weights
                + (1.0 - self.ema_decay) * cpu_weights
            )
        weights = self._ema_weights.to(device=device)
        for _ in range(8):
            weights = weights / weights.mean().clamp_min(self.eps)
            weights = weights.clamp(self.min_weight, self.max_weight)
        if not gated:
            weights = torch.ones_like(weights)

        combined: list[Gradient] = []
        for parameter_index in range(parameter_count):
            values = [
                (weight * gradients[parameter_index])
                for weight, gradients in zip(weights, reference_gradients)
                if gradients[parameter_index] is not None
            ]
            if not values:
                combined.append(None)
            else:
                combined.append(sum(values) / len(reference_gradients))

        stats: dict[str, float] = {
            "reference_gradient_alignment": alignment,
            "reference_gradient_norm_ratio": norm_ratio,
            "reference_gradient_gate": float(gated),
        }
        stats.update(
            {
                f"reference_gradient_norm_{index}": float(value.detach().cpu())
                for index, value in enumerate(norms)
            }
        )
        stats.update(
            {
                f"reference_gradient_weight_{index}": float(value.detach().cpu())
                for index, value in enumerate(weights)
            }
        )
        stats.update(
            {
                f"reference_gradient_loss_weight_{index}": float(value.detach().cpu())
                for index, value in enumerate(loss_weights)
            }
        )
        return combined, stats

    def state_dict(self) -> dict[str, torch.Tensor | None]:
        return {
            "ema_weights": None
            if self._ema_weights is None
            else self._ema_weights.detach().clone()
        }

    def load_state_dict(self, state: Mapping[str, Any] | None) -> None:
        if not state or state.get("ema_weights") is None:
            self._ema_weights = None
            return
        value = state["ema_weights"]
        self._ema_weights = torch.as_tensor(value, dtype=torch.float32).detach().cpu()
