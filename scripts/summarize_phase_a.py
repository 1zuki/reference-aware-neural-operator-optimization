"""Paired, scenario-level Phase A summaries; no test data or model loading."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata

OUT = Path("results/phase_a")
SEEDS = (36, 67, 101, 137)
CONTROL = "adamw"
CANDIDATE = "config_adamw"
N_BOOT = 5000


def summary(v):
    return {
        "n": len(v),
        "mean": v.mean(),
        "sd": v.std(ddof=1),
        "median": np.median(v),
        "minimum": v.min(),
        "maximum": v.max(),
    }


def ci(values):
    return np.quantile(values, [0.025, 0.975], axis=0).tolist()


def metadata(ids):
    terrain = {}
    cache = Path("experiments/reference_gradient_parent_confirmation/fast_cache/val")
    for shard in sorted(cache.glob("*.metadata.json")):
        m = json.loads(shard.read_text())
        for sid, kind in zip(m["scenario_id"], m["bathymetry_type"], strict=True):
            assert terrain.setdefault(sid, kind) == kind
    strengths = json.loads(
        Path("results/frozen_transfer/scenario_scores.json").read_text()
    )
    return (
        np.array([terrain[i] for i in ids]),
        np.array([strengths["scenario_strength"][i] for i in ids]),
    )


def disagreement(features, gains, ids):
    d, energy, _ = features.T
    terrain, strength = metadata(ids)
    gain = gains.mean(0)
    quartile = np.searchsorted(np.quantile(d, [0.25, 0.5, 0.75]), d)
    assert np.all(np.bincount(quartile) == 250)
    # Coefficient per SD of disagreement, holding log energy, strength and terrain fixed.
    x = np.column_stack([d, np.log(energy), strength])
    x = (x - x.mean(0)) / x.std(0)
    X = np.column_stack(
        [np.ones(len(d)), x, *[terrain == t for t in np.unique(terrain)[1:]]]
    )
    assert np.linalg.matrix_rank(X) == X.shape[1]

    def estimate(index):
        a, b = d[index], gain[index]
        corr = np.corrcoef(a, b)[0, 1]
        rho = np.corrcoef(rankdata(a), rankdata(b))[0, 1]
        beta = np.linalg.lstsq(X[index], b, rcond=None)[0][1]
        by_q = [b[quartile[index] == i].mean() for i in range(4)]
        return [corr, rho, beta, *by_q, by_q[-1] - by_q[0]]

    rng = np.random.default_rng(20261219)
    point = estimate(np.arange(len(d)))
    draws = np.array(
        [estimate(rng.integers(len(d), size=len(d))) for _ in range(N_BOOT)]
    )
    names = [
        "pearson",
        "spearman",
        "adjusted_per_sd",
        "Q1",
        "Q2",
        "Q3",
        "Q4",
        "Q4_minus_Q1",
    ]
    report = {
        k: {"value": v, "ci": ci(draws[:, i])}
        for i, (k, v) in enumerate(zip(names, point))
    }
    residual = gain - X @ np.linalg.lstsq(X, gain, rcond=None)[0]
    report.update(
        disagreement=summary(d),
        gain=summary(gain),
        residual_rms_by_quartile=[
            np.sqrt(np.mean(residual[quartile == i] ** 2)) for i in range(4)
        ],
        terrain_counts={t: int(sum(terrain == t)) for t in np.unique(terrain)},
        quartile_edges=np.quantile(d, [0.25, 0.5, 0.75]).tolist(),
        per_seed_adjusted=np.linalg.lstsq(X, gains.T, rcond=None)[0][1].tolist(),
        per_seed_q4_minus_q1=(
            gains[:, quartile == 3].mean(1) - gains[:, quartile == 0].mean(1)
        ).tolist(),
    )
    return report


def geometry(gradients):
    result = {}
    for name, values in gradients.items():
        assert values.shape == (4, 50, 9) and np.isfinite(values).all()
        pairs = values[:, :, :3]
        result[name] = {
            "negative_pairs": int((pairs < 0).sum()),
            "negative_by_seed": (pairs < 0).sum((1, 2)).tolist(),
            "pair_means": pairs.mean((0, 1)).tolist(),
            "lowest": pairs.min(),
            "mean": pairs.mean(),
            "any_conflict": int((pairs.min(2) < 0).sum()),
        }
        for label, start in [("equal", 3), ("config", 6)]:
            cos = values[:, :, start : start + 3]
            result[name][label] = {
                "mean": cos.mean(),
                "mean_minimum": cos.min(2).mean(),
                "negative": int((cos < 0).sum()),
                "per_seed_minimum_mean": cos.min(2).mean(1).tolist(),
            }
    return result


def contrast(control, candidate, metrics, mask):
    a, b = control[:, mask].mean(2), candidate[:, mask].mean(2)
    diff = b - a
    rng = np.random.default_rng(20261219)
    paired = diff.mean(0)
    draws = np.array(
        [
            paired[rng.integers(len(paired), size=len(paired))].mean(0)
            for _ in range(N_BOOT)
        ]
    )
    return {
        k: {
            "control": a[:, :, i].mean(),
            "candidate": b[:, :, i].mean(),
            "delta": paired[:, i].mean(),
            "ci": ci(draws[:, i]),
            "seed_deltas": diff[:, :, i].mean(1).tolist(),
        }
        for i, k in enumerate(metrics)
    }


def load_runs(ids, roster):
    scores, gradients = {}, {}
    for name, seeds in roster.items():
        scores[name] = {}
        for s in seeds:
            with np.load(OUT / f"{name}_{s}.npz") as run:
                assert np.array_equal(ids, run["ids"])
                values = run["scores"].astype(float)
                assert values.shape == (1000, 3, 7) and np.isfinite(values).all()
                scores[name][int(s)] = values
                metrics = list(run["metrics"])
                if name in (CONTROL, CANDIDATE) and int(s) in SEEDS:
                    gradients.setdefault(name, {})[int(s)] = run["gradients"]
    return (
        scores,
        metrics,
        {c: np.stack([g[s] for s in SEEDS]) for c, g in gradients.items()},
    )


def draw(features, gains, gradients):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
    d = features[:, 0]
    g = gains.mean(0)
    ax = axes[0]
    ax.scatter(d, g, alpha=0.22, s=10, color="#00767a", edgecolors="none")
    ax.axhline(0, color=".2", lw=0.8)
    groups = np.array_split(np.argsort(d), 10)
    ax.plot(
        [d[i].mean() for i in groups],
        [g[i].mean() for i in groups],
        "o-",
        color="#b04117",
        ms=4,
        label="Decile means",
    )
    ax.set(xlabel="Relative target disagreement", ylabel="AdamW error − ConFIG error")
    ax.legend(frameon=False, fontsize=9)
    for ax, name, title in zip(axes[1:], (CONTROL, CANDIDATE), ("AdamW", "ConFIG")):
        values = gradients[name].reshape(-1, 9)
        series = [*values[:, :3].T, values[:, 3:6].min(1), values[:, 6:].min(1)]
        boxes = ax.boxplot(
            series,
            tick_labels=["H–M", "H–B", "M–B", "Mean", "ConFIG"],
            patch_artist=True,
            flierprops={"markersize": 2},
        )
        for patch, color in zip(
            boxes["boxes"], ["#c6dce6"] * 3 + ["#f4c2aa", "#9cd7ce"]
        ):
            patch.set_facecolor(color)
        ax.axvline(3.5, color=".6", ls=":")
        ax.set(xlabel="Pair cosine   |   Minimum alignment", ylabel="Cosine")
        ax.set_title(f"{title} checkpoints", loc="left", weight="bold")
    axes[0].set_title("Scenario gains", loc="left", weight="bold")
    low = min(ax.get_ylim()[0] for ax in axes[1:])
    for ax in axes[1:]:
        ax.set_ylim(low, 1.02)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=9)
    fig.savefig(OUT / "diagnostics.png", dpi=170)
    plt.close(fig)


def main():
    with np.load(OUT / "features.npz") as data:
        ids, features = data["ids"], data["features"].astype(float)
    roster = json.loads(
        Path("results/frozen_transfer/scenario_scores.json").read_text()
    )["runs"]
    scores, metrics, gradients = load_runs(ids, roster)
    assert sum(map(len, scores.values())) == 26
    gains = np.stack(
        [(scores[CONTROL][s] - scores[CANDIDATE][s])[:, :, 0].mean(1) for s in SEEDS]
    )
    assert np.isclose(gains.mean(), 0.00675009839, atol=1e-6)
    draw(features, gains, gradients)
    report = {
        "disagreement": disagreement(features, gains, ids),
        "gradients": geometry(gradients),
        "physical": {},
        "runs": {},
    }
    for name, runs in scores.items():
        report["runs"][name] = {
            s: dict(zip(metrics, values.mean((0, 1)))) for s, values in runs.items()
        }
    # Upper decile by true maximum crest over the three references, not source strength.
    extreme = features[:, 2] >= np.quantile(features[:, 2], 0.9)
    assert extreme.sum() == 100
    report["extreme_threshold"] = features[extreme, 2].min()
    for name, baseline in [
        (CANDIDATE, CONTROL),
        ("pcgrad_adamw", CONTROL),
        ("cagrad_adamw", CONTROL),
        ("cagrad_adam", CONTROL),
        ("cagrad_madam_adam", "cagrad_adam"),
    ]:
        seeds = sorted(scores[name].keys() & scores[baseline].keys())
        a, b = [np.stack([scores[c][s] for s in seeds]) for c in (baseline, name)]
        report["physical"][name] = {
            "control": baseline,
            "seeds": seeds,
            "all": contrast(a, b, metrics, slice(None)),
            "extreme": contrast(a, b, metrics, extreme),
        }
    (OUT / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
