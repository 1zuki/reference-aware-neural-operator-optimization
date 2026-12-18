"""Validation-only frozen checkpoint diagnostics. Run from the repository root."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.run_frozen_transfer_evaluation import REFERENCE_NAMES, _load_model
from src.data.pooled_adapter import PooledReferenceDataset
from src.training.losses import horizon_weighted_mse
from src.training.published_gradients import ConFIG, pack_gradients

DATA = Path(
    "tsunami-surrogate/data/linux/processed/pooled_reference_ablation/conditioned"
)
CACHE = Path("experiments/reference_gradient_parent_confirmation/fast_cache/val")
RUNS = Path("experiments/published_optimizers_256")
OUT = Path("results/phase_a")
SEEDS = (36, 67, 101, 137)
PAIR = ("adamw", "config_adamw")
METRICS = (
    "relative",
    "peak",
    "timing_frames",
    "max_map",
    "late_rmse",
    "shortfall",
    "bias",
)


def gradient_stats(model, prediction, target):
    params = tuple(model.parameters())
    rows = [
        torch.autograd.grad(
            horizon_weighted_mse(prediction[:, r], target[:, r]),
            params,
            retain_graph=r < 2,
            allow_unused=True,
        )
        for r in range(3)
    ]
    combined, _ = ConFIG().combine(rows)
    g, _ = pack_gradients([*rows, combined])
    raw = g[:3]
    units = torch.nn.functional.normalize(
        torch.cat([g, raw.mean(0, keepdim=True)]), dim=1
    )
    gram = units.double() @ units[:3].double().T
    return torch.cat((gram[0, 1:3], gram[1, 2:3], gram[4], gram[3])).cpu().numpy()


def errors(p, y, scale, offset):
    """Batch x reference x metric; both arguments are normalized B,R,T,H,W fields."""
    delta = p - y
    rel = delta.square().sum((2, 3, 4)).sqrt() / y.square().sum((2, 3, 4)).sqrt()
    p, y = p * scale + offset, y * scale + offset
    peak, tp = p.flatten(3).amax(3).max(2)
    actual, ty = y.flatten(3).amax(3).max(2)
    bias = peak - actual
    maps = (p.amax(2) - y.amax(2)).abs().mean((2, 3))
    late = delta[:, :, -10:].square().mean((2, 3, 4)).sqrt() * scale
    return (
        torch.stack(
            (rel, bias.abs(), (tp - ty).abs(), maps, late, (-bias).clamp_min(0), bias),
            dim=-1,
        )
        .cpu()
        .numpy()
    )


def main():
    torch.set_num_threads(2)
    hashes = json.loads((RUNS / "protocol.json").read_text())["data_sha256"]
    norm = DATA / "normalization_stats.json"
    for path, key in [
        (DATA / "val/shards_manifest.json", "val_manifest"),
        (norm, "val_normalization"),
    ]:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == hashes[key]
    stats = json.loads(norm.read_text())["targets"]
    assert stats["enabled"] and stats["variable"] == "eta" and stats["scale"] > 0
    scale, offset = stats["scale"], stats["offset"]
    data = PooledReferenceDataset(DATA / "val", fast_cache_dir=CACHE, cache_size=24)
    assert data.contract.split == "val" and data.reference_names == REFERENCE_NAMES
    frozen = json.loads(
        Path("results/frozen_transfer/scenario_scores.json").read_text()
    )
    ids = np.array(data.scenario_ids)
    assert len(ids) == 1000 and set(ids) == frozen["scenario_strength"].keys()
    order = np.random.default_rng(20261219).permutation(len(ids))
    ids = ids[order]
    OUT.mkdir(parents=True, exist_ok=True)
    batches, features = [], []
    for indices in order.reshape(-1, 20):
        rows = [data[int(i)] for i in indices]
        x = torch.stack([r["x"] for r in rows])
        y = torch.stack([r["y"] for r in rows])
        batches.append((x, y))
        z = y.flatten(2) * scale + offset
        norms = z.norm(dim=2)
        disagreement = torch.stack(
            [
                2 * (z[:, i] - z[:, j]).norm(dim=1) / (norms[:, i] + norms[:, j])
                for i, j in ((0, 1), (0, 2), (1, 2))
            ]
        ).mean(0)
        features.append(
            torch.stack((disagreement, z.square().mean((1, 2)), z.amax((1, 2))), 1)
        )
    features = torch.cat(features).numpy()
    assert np.isfinite(features).all()
    np.savez(OUT / "features.npz", ids=ids, features=features)
    print("Validation features ready", flush=True)
    runs = frozen["runs"]
    roster = [(c, int(s)) for c in runs for s in runs[c]]
    assert len(roster) == 26
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref = torch.arange(3, device=device).repeat(20)
    for c, seed in sorted(
        roster, key=lambda item: (item[0] not in PAIR, item[1], item[0])
    ):
        path = OUT / f"{c}_{seed}.npz"
        diagnostic = c in PAIR and seed in SEEDS
        expected = np.array(
            [[runs[c][str(seed)][f"{sid}|{r}"] for r in range(3)] for sid in ids]
        )
        if path.exists():
            with np.load(path) as done:
                assert np.array_equal(ids, done["ids"]) and done["scores"].shape == (
                    1000,
                    3,
                    7,
                )
                assert len(done["gradients"]) == (50 if diagnostic else 0)
                assert tuple(done["metrics"]) == METRICS
                assert (
                    np.isfinite(done["scores"]).all()
                    and np.isfinite(done["gradients"]).all()
                )
                assert np.abs(done["scores"][:, :, 0] - expected).max() < 1e-4
            continue
        model = _load_model(RUNS / c / f"seed_{seed}", data, device)
        scores, gradients = [], []
        for x, y in batches:
            y = y.to(device)
            with torch.set_grad_enabled(diagnostic):
                p = model(x.to(device).repeat_interleave(3, 0), ref).reshape_as(y)
                if diagnostic:
                    gradients.append(gradient_stats(model, p, y))
            scores.append(errors(p.detach(), y, scale, offset))
        scores = np.concatenate(scores)
        diff = np.abs(scores[:, :, 0] - expected).max()
        print(c, seed, "max replay deviation", diff, flush=True)
        assert (
            diff < 1e-4 and np.isfinite(scores).all() and np.isfinite(gradients).all()
        )
        np.savez(path, ids=ids, scores=scores, gradients=gradients, metrics=METRICS)
        del model


if __name__ == "__main__":
    main()
