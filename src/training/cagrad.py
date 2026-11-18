from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from scipy.optimize import minimize

from .reference_gradient import Gradient


@dataclass(frozen=True)
class CAGrad:
    """CAGrad direction, followed separately by clipping and AdamW.

    Solves Liu et al. (2021), Eq. (3)'s simplex dual. Complex tensors use
    the real Euclidean product of their real and imaginary coordinates.
    The official rescale=1 convention divides the direction by 1+c**2.
    """

    c: float = 0.4
    rescale: int = 1
    eps: float = 1e-12
    tolerance: float = 1e-10
    max_iterations: int = 200

    def __post_init__(self) -> None:
        if not np.isfinite(self.c) or not 0 <= self.c < 1:
            raise ValueError("CAGrad c must be finite and in [0, 1)")
        if self.rescale not in (0, 1, 2):
            raise ValueError("CAGrad rescale must be 0, 1, or 2")
        if not 0 < self.eps < 1 or not 0 < self.tolerance < 1:
            raise ValueError("CAGrad numerical tolerances must be in (0, 1)")
        if self.max_iterations < 1:
            raise ValueError("CAGrad max_iterations must be positive")

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> CAGrad:
        return cls(
            **{
                key: config[key]
                for key in ("c", "rescale", "eps", "tolerance", "max_iterations")
                if key in config
            }
        )

    @torch.no_grad()
    def combine(
        self,
        reference_gradients: Sequence[Sequence[Gradient]],
        reference_losses: Sequence[torch.Tensor | float] | None = None,
    ) -> tuple[list[Gradient], dict[str, float]]:
        del reference_losses
        count = len(reference_gradients)
        if count < 2 or not reference_gradients[0]:
            raise ValueError("CAGrad needs at least two non-empty objective gradients")
        parameter_count = len(reference_gradients[0])
        if any(len(row) != parameter_count for row in reference_gradients):
            raise ValueError("CAGrad objective parameter rosters differ")
        first = next(
            (g for row in reference_gradients for g in row if g is not None), None
        )
        if first is None:
            raise ValueError("CAGrad gradients cannot all be None")
        gram = torch.zeros((count, count), device=first.device, dtype=torch.float64)
        for left in range(count):
            for right in range(left, count):
                value = torch.zeros((), device=first.device, dtype=torch.float64)
                for g, h in zip(reference_gradients[left], reference_gradients[right]):
                    if g is not None and h is not None:
                        value += torch.vdot(g.reshape(-1), h.reshape(-1)).real
                gram[left, right] = value
                gram[right, left] = value
        matrix = gram.cpu().numpy()
        if not np.isfinite(matrix).all():
            raise FloatingPointError("Non-finite CAGrad gradient Gram matrix")
        # Uniform rescaling preserves the dual minimizer, avoiding scale-dependent
        # SLSQP stopping for the small late-training gradients.
        magnitude = float(np.max(np.abs(matrix)))
        matrix = matrix / magnitude if magnitude else matrix
        uniform = np.full(count, 1.0 / count)
        coefficient = self.c * np.sqrt(max(float(matrix.mean()), 0.0))
        iterations = 0
        gap = 0.0
        weights = uniform
        if coefficient > 0:
            linear = matrix @ uniform

            def objective(w):
                return float(
                    w @ linear
                    + coefficient * np.sqrt(max(float(w @ matrix @ w), 0.0) + self.eps)
                )

            def jacobian(w):
                norm = np.sqrt(max(float(w @ matrix @ w), 0.0) + self.eps)
                return linear + coefficient * (matrix @ w) / norm

            result = minimize(
                objective,
                uniform,
                jac=jacobian,
                method="SLSQP",
                bounds=[(0.0, 1.0)] * count,
                constraints={
                    "type": "eq",
                    "fun": lambda w: w.sum() - 1.0,
                    "jac": lambda w: np.ones_like(w),
                },
                options={"ftol": self.tolerance, "maxiter": self.max_iterations},
            )
            weights = result.x
            derivative = jacobian(weights)
            gap = max(0.0, float(weights @ derivative - derivative.min()))
            if (
                not result.success
                or not np.isfinite(weights).all()
                or weights.min() < -1e-8
                or abs(weights.sum() - 1) > 1e-8
                or gap > 2e-5
                or objective(weights) > objective(uniform) + 1e-8
            ):
                raise RuntimeError(
                    f"CAGrad simplex solve failed: {result.message}; gap={gap:.3g}"
                )
            iterations = int(result.nit)
        weighted_norm = np.sqrt(max(float(weights @ matrix @ weights), 0.0) + self.eps)
        multiplier = coefficient / weighted_norm
        scale = (1.0, 1.0 + self.c**2, 1.0 + self.c)[self.rescale]
        combined: list[Gradient] = []
        for index in range(parameter_count):
            values = [
                (r, row[index])
                for r, row in enumerate(reference_gradients)
                if row[index] is not None
            ]
            if not values:
                combined.append(None)
                continue
            direction = (
                sum(
                    (1.0 / count + multiplier * float(weights[r])) * value
                    for r, value in values
                )
                / scale
            )
            combined.append(direction)
        stats = {
            "cagrad_solver_iterations": float(iterations),
            "cagrad_simplex_gap": gap,
            "cagrad_c": self.c,
            **{f"cagrad_weight_{r}": float(value) for r, value in enumerate(weights)},
        }
        return combined, stats
