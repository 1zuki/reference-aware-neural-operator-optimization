"""Real-coordinate adaptations of published multi-objective gradient rules."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence

import torch

from .cagrad import CAGrad
from .reference_gradient import Gradient


def pack_gradients(rows: Sequence[Sequence[Gradient]]):
    if len(rows) < 2 or not rows[0] or any(len(r) != len(rows[0]) for r in rows):
        raise ValueError("Expected matching parameter rosters for at least two tasks")
    templates = [next((g for g in col if g is not None), None) for col in zip(*rows)]
    if all(g is None for g in templates):
        raise ValueError("All task gradients are unused")
    packed = []
    for row in rows:
        parts = []
        for value, template in zip(row, templates):
            if template is None:
                continue
            if value is None:
                value = torch.zeros_like(template)
            if (value.shape, value.dtype, value.device) != (
                template.shape,
                template.dtype,
                template.device,
            ):
                raise ValueError("Task gradient shape, dtype, or device mismatch")
            parts.append(
                torch.view_as_real(value).reshape(-1)
                if value.is_complex()
                else value.reshape(-1)
            )
        packed.append(torch.cat(parts))
    matrix = torch.stack(packed)
    if not bool(torch.isfinite(matrix).all()):
        raise FloatingPointError("Non-finite task gradients")
    return matrix, templates


def unpack_gradient(vector: torch.Tensor, templates):
    if not bool(torch.isfinite(vector).all()):
        raise FloatingPointError("Non-finite combined gradient")
    result = []
    offset = 0
    for template in templates:
        if template is None:
            result.append(None)
            continue
        count = template.numel() * (2 if template.is_complex() else 1)
        value = vector[offset : offset + count]
        if template.is_complex():
            value = torch.view_as_complex(
                value.to(template.real.dtype).reshape(*template.shape, 2).contiguous()
            )
        else:
            value = value.to(template.dtype).reshape(template.shape)
        result.append(value.clone())
        offset += count
    if offset != vector.numel():
        raise ValueError("Combined gradient dimension mismatch")
    return result


class PCGrad:
    """Algorithm 1, Yu et al. (2020); mean aggregation for the mean-loss task.

    Each row is projected against unmodified other-task rows in an independent
    random order. A private CPU generator avoids changing model randomness.
    """

    def __init__(self, seed: int):
        self.generator = torch.Generator(device="cpu").manual_seed(seed)

    @torch.no_grad()
    def combine(self, reference_gradients, reference_losses=None):
        gradients, templates = pack_gradients(reference_gradients)
        projected = gradients.clone()
        projections = 0
        for i in range(len(gradients)):
            others = [j for j in range(len(gradients)) if j != i]
            order = torch.randperm(len(others), generator=self.generator).tolist()
            for index in order:
                j = others[index]
                dot = projected[i].double() @ gradients[j].double()
                norm2 = gradients[j].double().square().sum()
                if dot < 0 and norm2 > 0:
                    projected[i].sub_(gradients[j] * (dot / norm2).to(gradients.dtype))
                    projections += 1
        return unpack_gradient(projected.mean(0), templates), {
            "pcgrad_projections": float(projections)
        }

    def state_dict(self):
        return {"generator_state": self.generator.get_state()}

    def load_state_dict(self, state):
        self.generator.set_state(state["generator_state"].cpu())


class ConFIG:
    """Equal-weight ConFIG with ProjectionLength and explicit sum/mean scaling.

    Solve the small task Gram system instead of a wide parameter-space SVD.
    The pseudoinverse also gives finite directions for rank-deficient systems;
    positive alignment is reported rather than assumed for infeasible systems.
    """

    def __init__(self, reduction: str = "mean"):
        if reduction not in {"mean", "sum"}:
            raise ValueError("ConFIG reduction must be mean or sum")
        self.reduction = reduction

    @torch.no_grad()
    def combine(self, reference_gradients, reference_losses=None):
        gradients, templates = pack_gradients(reference_gradients)
        norms = torch.linalg.vector_norm(gradients, dim=1)
        units = gradients / torch.where(norms > 0, norms, 1).unsqueeze(1)
        gram = (units.double() @ units.double().T).cpu()
        weights = torch.linalg.pinv(gram, hermitian=True, rtol=1e-10) @ torch.ones(
            len(gradients), dtype=gram.dtype
        )
        direction = weights.to(units) @ units
        norm = torch.linalg.vector_norm(direction)
        unit = direction / norm if norm > 0 else torch.zeros_like(direction)
        dots = gradients @ unit
        length = dots.sum()
        if self.reduction == "mean":
            length /= len(gradients)
        combined = unit * length
        return unpack_gradient(combined, templates), {
            "config_conflicting_tasks": float(((gradients @ combined) < -1e-10).sum()),
            "config_system_residual": float(
                torch.linalg.vector_norm(gram @ weights - 1)
            ),
        }

    def state_dict(self):
        return {}

    def load_state_dict(self, state):
        if state:
            raise ValueError("ConFIG has no persistent state")


class MAdam:
    """Full-pair MAdam preconditioner around CAGrad, with uniform preference.

    Implements the official full-Fisher (stochastic=False) variant. All three
    gradients are already available to CAGrad; no two-backward cost claim is
    made. Fisher coordinates include real and imaginary parts separately.
    """

    def __init__(self, cagrad: CAGrad, beta=0.999, eps_damp=1e-8, eps_num=1e-12):
        if not math.isfinite(beta) or not 0 <= beta < 1:
            raise ValueError("MAdam beta must be in [0, 1)")
        if not all(math.isfinite(e) and e > 0 for e in (eps_damp, eps_num)):
            raise ValueError("MAdam damping and floor must be finite and positive")
        self.cagrad = cagrad
        self.beta, self.eps_damp, self.eps_num = beta, eps_damp, eps_num
        self.step = 0
        self.fisher = None

    @torch.no_grad()
    def combine(self, reference_gradients, reference_losses=None):
        gradients, templates = pack_gradients(reference_gradients)
        direction, stats = self.cagrad.combine(reference_gradients, reference_losses)
        flat, _ = pack_gradients([direction, direction])
        pairs = list(itertools.combinations_with_replacement(range(len(gradients)), 2))
        shape = (len(pairs), gradients.shape[1])
        if self.fisher is None:
            self.fisher = torch.zeros(
                shape, device=gradients.device, dtype=gradients.dtype
            )
        if self.fisher.shape != shape:
            raise ValueError("MAdam task/parameter roster changed")
        self.fisher = self.fisher.to(gradients)
        for index, (i, j) in enumerate(pairs):
            self.fisher[index].mul_(self.beta).addcmul_(
                gradients[i], gradients[j], value=1 - self.beta
            )
        self.step += 1
        curvature = torch.zeros_like(flat[0])
        for index, (i, j) in enumerate(pairs):
            curvature.add_(
                self.fisher[index], alpha=(1 if i == j else 2) / len(gradients) ** 2
            )
        alpha = min(1.0, self.step / max(int(1 / (1 - self.beta)), 1))
        denominator = (
            alpha * (curvature.clamp_min(0) + self.eps_damp).sqrt() + 1 - alpha
        ).clamp_min(self.eps_num)
        return unpack_gradient(flat[0] / denominator, templates), {
            **stats,
            "madam_warmup_fraction": alpha,
        }

    def state_dict(self):
        return {
            "step": self.step,
            "fisher": self.fisher,
            "settings": (self.beta, self.eps_damp, self.eps_num),
        }

    def load_state_dict(self, state):
        if tuple(state["settings"]) != (self.beta, self.eps_damp, self.eps_num):
            raise ValueError("MAdam settings changed on resume")
        self.step = int(state["step"])
        self.fisher = state["fisher"].clone() if state["fisher"] is not None else None


def build_gradient_policy(config, seed):
    method = config.get("method", "none")
    if method == "none":
        return None
    if method == "pcgrad":
        return PCGrad(seed)
    if method == "config":
        return ConFIG(config.get("reduction", "mean"))
    cagrad = CAGrad.from_config(config.get("cagrad", {}))
    if method == "cagrad":
        return cagrad
    if method == "cagrad_madam":
        return MAdam(cagrad, **config.get("madam", {}))
    raise ValueError(f"Unknown multi-objective policy: {method}")
