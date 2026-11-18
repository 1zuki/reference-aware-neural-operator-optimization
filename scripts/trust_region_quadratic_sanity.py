#!/usr/bin/env python
"""Synthetic sanity gate for a reference-conditional trust-region update.

The test compares equal-gradient AdamW against a bounded family of
reference-conditioned Adam proposals on fixed conflicting anisotropic
quadratics. It is deliberately independent of the tsunami data and training
engine. A real implementation is justified only if the trust-region rule
improves the worst objective on most seeds without non-finite trajectories.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TARGETS = np.asarray([[2.0, 0.0], [-2.0, 0.0], [0.0, 2.5]], dtype=np.float64)
HESSIANS = np.asarray(
    [
        [[1.0, 0.0], [0.0, 4.0]],
        [[3.0, 0.0], [0.0, 1.0]],
        [[1.5, 0.0], [0.0, 2.5]],
    ],
    dtype=np.float64,
)
SEEDS = (18, 36, 67, 1729, 2718)
STEPS = 160
LEARNING_RATE = 0.08
BETA1 = 0.9
BETA2 = 0.99
EPS = 1.0e-8
WEIGHT_DECAY = 0.0
TRUST_RADIUS = 0.35
TRUST_SLACK = 0.02
BLEND_FRACTIONS = (0.25, 0.5, 1.0)


@dataclass
class AdamState:
    first: np.ndarray
    second: np.ndarray
    step: int = 0

    @classmethod
    def create(cls) -> AdamState:
        return cls(np.zeros(2, dtype=np.float64), np.zeros(2, dtype=np.float64))

    def proposal(self, gradient: np.ndarray, parameter: np.ndarray) -> np.ndarray:
        step = self.step + 1
        first = BETA1 * self.first + (1.0 - BETA1) * gradient
        second = BETA2 * self.second + (1.0 - BETA2) * gradient**2
        first_hat = first / (1.0 - BETA1**step)
        second_hat = second / (1.0 - BETA2**step)
        return -LEARNING_RATE * (
            first_hat / (np.sqrt(second_hat) + EPS) + WEIGHT_DECAY * parameter
        )

    def commit(self, gradient: np.ndarray) -> None:
        self.first = BETA1 * self.first + (1.0 - BETA1) * gradient
        self.second = BETA2 * self.second + (1.0 - BETA2) * gradient**2
        self.step += 1


def objective_losses(parameter: np.ndarray) -> np.ndarray:
    differences = parameter[None, :] - TARGETS
    return 0.5 * np.einsum("ni,nij,nj->n", differences, HESSIANS, differences)


def gradients(parameter: np.ndarray) -> np.ndarray:
    return np.einsum("nij,nj->ni", HESSIANS, parameter[None, :] - TARGETS)


def _bounded_candidate(
    baseline: np.ndarray, candidate: np.ndarray, radius: float
) -> np.ndarray:
    maximum = radius * max(float(np.linalg.norm(baseline)), EPS)
    deviation = candidate - baseline
    norm = float(np.linalg.norm(deviation))
    if norm <= maximum:
        return candidate
    return baseline + deviation * (maximum / norm)


def _run(seed: int, trust_region: bool) -> dict[str, float | int | bool]:
    rng = np.random.default_rng(seed)
    initial = np.asarray([0.5, -0.5], dtype=np.float64)
    initial += rng.normal(0.0, 0.15, size=2)
    parameter = initial.copy()
    state = AdamState.create()
    gate_count = 0
    finite = True
    for _ in range(STEPS):
        per_reference_gradients = gradients(parameter)
        mean_gradient = per_reference_gradients.mean(axis=0)
        baseline = state.proposal(mean_gradient, parameter)
        selected = baseline
        if trust_region:
            current = objective_losses(parameter)
            candidates = [("baseline", baseline)]
            for reference_gradient in per_reference_gradients:
                proposal = state.proposal(reference_gradient, parameter)
                for fraction in BLEND_FRACTIONS:
                    blended = (1.0 - fraction) * baseline + fraction * proposal
                    candidates.append(
                        (
                            "candidate",
                            _bounded_candidate(baseline, blended, TRUST_RADIUS),
                        )
                    )
            scored: list[tuple[float, float, np.ndarray]] = []
            baseline_loss = objective_losses(parameter + baseline)
            for label, candidate in candidates:
                losses = objective_losses(parameter + candidate)
                relative_change = (losses - current) / np.maximum(current, EPS)
                if np.max(relative_change) > TRUST_SLACK:
                    continue
                if float(np.max(losses)) > float(np.max(baseline_loss)) + 1.0e-12:
                    continue
                scored.append((float(np.max(losses)), float(np.mean(losses)), candidate))
            if scored:
                scored.sort(key=lambda row: (row[0], row[1]))
                selected = scored[0][2]
                if not np.allclose(selected, baseline):
                    gate_count += 1
                if float(np.max(objective_losses(parameter + selected))) > float(
                    np.max(objective_losses(parameter + baseline))
                ) + 1.0e-12:
                    raise AssertionError("trust-region selection worsened baseline worst loss")
        parameter += selected
        state.commit(mean_gradient)
        finite = finite and bool(np.isfinite(parameter).all())
        if not finite:
            break
    losses = objective_losses(parameter)
    return {
        "seed": seed,
        "finite": finite,
        "mean_loss": float(np.mean(losses)),
        "worst_loss": float(np.max(losses)),
        "gate_count": gate_count,
        "final_x": float(parameter[0]),
        "final_y": float(parameter[1]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("/tmp/trust_region_quadratic_sanity.json"))
    args = parser.parse_args()
    baseline = [_run(seed, False) for seed in SEEDS]
    candidate = [_run(seed, True) for seed in SEEDS]
    improvements = [
        base["worst_loss"] - trial["worst_loss"]
        for base, trial in zip(baseline, candidate, strict=True)
    ]
    passed = (
        all(bool(row["finite"]) for row in baseline + candidate)
        and sum(value > 1.0e-5 for value in improvements) >= 4
        and all(value >= -1.0e-10 for value in improvements)
    )
    payload = {
        "schema_id": "rps.reference-conditional-trust-region-quadratic.v1",
        "passed": passed,
        "protocol": {
            "seeds": list(SEEDS),
            "steps": STEPS,
            "learning_rate": LEARNING_RATE,
            "trust_radius": TRUST_RADIUS,
            "trust_slack": TRUST_SLACK,
            "blend_fractions": list(BLEND_FRACTIONS),
        },
        "baseline": baseline,
        "candidate": candidate,
        "worst_loss_improvements": improvements,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"passed": passed, "worst_loss_improvements": improvements}, sort_keys=True))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
