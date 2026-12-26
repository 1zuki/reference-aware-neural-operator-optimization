"""Run `python -m scripts.build_ds106_figures` from the study root. Validation only."""

import hashlib
import json

import matplotlib.pyplot as plt
import numpy as np
import torch

from scripts.analyze_optimizer_histories import select
from scripts.build_optimizer_paper_figures import OUT, PARENT_RUNS, RUNS, load_rows
from scripts.run_frozen_transfer_evaluation import REFERENCE_NAMES, _load_model
from scripts.run_phase_a import DATA, PAIR
from scripts.run_phase_a import OUT as PHASE_A
from src.data.pooled_adapter import PooledReferenceDataset

SEEDS = [18, 36, 67, 101, 137]
CAP = 121856
STYLES = {
    "adamw": ("AdamW", "#224575", "-"),
    "config_adamw": ("ConFIG", "#006a74", "--"),
    "cagrad_adamw": ("CAGrad", "#5253a4", "-."),
    "pcgrad_adamw": ("PCGrad", "#bd4a17", ":"),
    "cagrad_madam_adam": ("CAGrad + MAdam", "#803968", (0, (5, 2, 1, 2, 1, 2))),
}


def trajectories():
    curves, retained = {}, {}
    for row in load_rows():
        name, seed = row["optimizer"], row["seed"]
        root = PARENT_RUNS if seed == 18 and name in ("adamw", "cagrad_adamw") else RUNS
        history = json.loads((root / name / f"seed_{seed}/history.json").read_text())
        assert [r["epoch"] for r in history] == list(range(1, 257))
        passes = 476 if name == "adamw" else 1428
        assert all(r["train"]["backward_passes"] == passes for r in history)
        assert select(history)["epoch"] == row["best_epoch"]
        scores = np.array([r["val"]["worst_reference_rel_l2"] for r in history])
        assert np.isfinite(scores).all()
        curves[name, seed] = scores
        if name in PAIR:
            # The checkpoint criterion is pooled error, not the plotted maximum.
            picks = [select(history[:k])["epoch"] - 1 for k in range(1, 257)]
            retained[name, seed] = scores[picks]
    assert len(curves) == 28
    for seed in SEEDS:
        np.testing.assert_array_equal(
            curves["cagrad_adam", seed], curves["cagrad_adamw", seed]
        )
    return curves, retained


def convergence(curves, retained):
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.1, 2.7), layout="constrained")
    epochs = np.arange(1, 257)
    means, c_data = {}, {}
    for name, (label, color, style) in STYLES.items():
        seeds = [18, 101, 137] if name == "cagrad_madam_adam" else SEEDS
        runs = np.stack([curves[name, s] for s in seeds])
        mean = runs.mean(0)
        means[name] = mean
        line = {
            "color": color,
            "ls": style,
            "lw": 1.35,
            "zorder": 4 if name in PAIR else 2,
        }
        a.plot(epochs, mean, label=label, **line)
        if name not in PAIR:
            continue
        late = runs[:, 39:]
        sd = late.std(0, ddof=1)
        b.fill_between(
            epochs[39:], mean[39:] - sd, mean[39:] + sd, color=color, alpha=0.13
        )
        b.plot(epochs[39:], mean[39:], **line)
        passes = 476 if name == "adamw" else 1428
        kept = np.stack([retained[name, s] for s in seeds])[:, : CAP // passes]
        calls = passes * epochs[: kept.shape[1]]
        # Extend the last available checkpoint only to the common pass limit.
        start = np.searchsorted(calls, 30000) - 1
        c_x = np.r_[calls[start:], CAP] / 1000
        c_y = np.r_[kept.mean(0)[start:], kept[:, -1].mean()]
        c_data[name] = (c_x, c_y)
        c.step(c_x, c_y, where="post", **line)
        print(label, "mean at epochs 25, 50, 128, 256:", mean[[24, 49, 127, 255]])
    a.set(
        title="(a) All updates",
        xlabel="Epoch",
        ylabel=r"Worst-reference relative $L_2$",
        xticks=[1, 64, 128, 192, 256],
    )
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes

    a_zoom = inset_axes(a, width="48%", height="48%", loc="upper right", borderpad=1)
    for name, (label, color, style) in STYLES.items():
        a_zoom.plot(epochs, means[name], color=color, ls=style, lw=1.0)
    a_zoom.set(xlim=(80, 256), ylim=(0.2545, 0.267), xticks=[100, 180, 256],
               yticks=[0.255, 0.260, 0.265])
    a_zoom.set_title("late view", fontsize=7, pad=2)
    a_zoom.tick_params(labelsize=6)
    a_zoom.grid(axis="y", color="#dfe5e8", lw=0.4)
    b.set(title="(b) Late training", xlabel="Epoch", xticks=[40, 100, 160, 220, 256])
    c.axvline(CAP / 1000, color=".35", lw=0.8, ls=":")
    c.set(
        title="(c) Retained checkpoint",
        xlabel="Backward passes (thousands)",
        xlim=(30, 125),
        xticks=[30, 60, 90, 120],
    )
    c_zoom = inset_axes(c, width="48%", height="48%", loc="upper right", borderpad=1)
    for name, (label, color, style) in STYLES.items():
        if name not in c_data:
            continue
        c_zoom.step(*c_data[name], where="post", color=color, ls=style, lw=0.9)
    c_zoom.set(xlim=(80, 122), ylim=(0.257, 0.263), xticks=[85, 105, 120],
               yticks=[0.258, 0.260, 0.262])
    c_zoom.set_title("budget end", fontsize=7, pad=2)
    c_zoom.tick_params(labelsize=6)
    c_zoom.grid(axis="y", color="#dfe5e8", lw=0.4)
    common_x = np.linspace(30, CAP / 1000, 1000)
    adam, config = np.interp(common_x, *c_data["adamw"]), np.interp(common_x, *c_data["config_adamw"])
    crossing = np.flatnonzero(config <= adam)
    if crossing.size:
        cross = common_x[crossing[0]]
        c.axvline(cross, color="#D55E00", lw=0.8, ls=":")
        c.annotate(f"ConFIG ~{cross:.0f}k",
                   xy=(cross, np.interp(cross, *c_data["config_adamw"])),
                   xytext=(cross + 7, 0.264), color="#D55E00", fontsize=5.5,
                   ha="left", va="bottom",
                   arrowprops={"arrowstyle": "->", "color": "#D55E00", "lw": 0.7})
    c.margins(y=0.1)
    for ax in (a, b, c):
        ax.grid(axis="y", color="#dfe5e8", lw=0.5)
    fig.legend(
        *a.get_legend_handles_labels(),
        loc="outside lower center",
        ncols=5,
        frameon=False,
        columnspacing=1.2,
    )
    fig.savefig(OUT / "optimizer_convergence.pdf")
    plt.close(fig)


def paired_seeds(retained):
    baseline = np.array([retained["adamw", s][-1] for s in SEEDS])
    full, cap = [
        np.array([retained["config_adamw", s][k - 1] for s in SEEDS])
        for k in (256, CAP // 1428)
    ]
    delta = 1000 * (np.stack([full, cap]) - baseline)
    np.testing.assert_allclose(delta.mean(1), [-3.909, -1.738], atol=0.001)
    print("Delta x 1000 (full, capped):", delta, "sample SD:", delta.std(1, ddof=1))
    fig, ax = plt.subplots(figsize=(3.35, 2.25), layout="constrained")
    y = np.arange(len(SEEDS))
    ax.axvline(0, color=".35", lw=0.8)
    ax.hlines(y, *delta, color="#aab6be", lw=1.6)
    ax.scatter(delta[0], y, c="#006a74", label="Equal updates", s=24, zorder=3)
    ax.scatter(
        delta[1],
        y,
        marker="D",
        facecolors="white",
        edgecolors="#224575",
        label="Pass cap",
        s=22,
        zorder=3,
    )
    ax.set(
        yticks=y,
        yticklabels=SEEDS,
        ylabel="Seed",
        ylim=(4.5, -0.5),
        xlabel=r"ConFIG minus AdamW ($\times 10^{-3}$)",
        xlim=(-5.9, 0.5),
    )
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncols=2, frameon=False)
    fig.savefig(OUT / "paired_budget.pdf")
    plt.close(fig)


@torch.inference_mode()
def spatial_example():
    hashes = json.loads((RUNS / "protocol.json").read_text())["data_sha256"]
    norm = DATA / "normalization_stats.json"
    for path, key in [
        (DATA / "val/shards_manifest.json", "val_manifest"),
        (norm, "val_normalization"),
    ]:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == hashes[key]
    stats = json.loads(norm.read_text())["targets"]
    assert stats["enabled"] and stats["variable"] == "eta" and stats["scale"] > 0
    data = PooledReferenceDataset(
        DATA / "val", fast_cache_dir=PHASE_A / "temporary_validation_cache"
    )
    assert data.contract.split == "val" and data.reference_names == REFERENCE_NAMES
    frozen = json.loads(
        (PHASE_A.parent / "frozen_transfer/scenario_scores.json").read_text()
    )
    strengths = frozen["scenario_strength"]
    assert len(strengths) == 1000 and set(strengths) == set(data.scenario_ids)
    median = np.median(list(strengths.values()))
    sid = min(strengths, key=lambda k: (abs(strengths[k] - median), k))
    print(sid, strengths[sid], "median:", median)
    row = data[data.scenario_ids.index(sid)]
    ref = data.reference_names.index("boussinesq")
    target = row["y"][ref]
    frames = [5, 25, 50]
    indices = np.array(frames) - 1
    fields = [target[indices].numpy()]
    for name in PAIR:
        model = _load_model(RUNS / name / "seed_101", data, torch.device("cpu"))
        prediction = model(row["x"][None], torch.tensor([ref]))[0]
        score = float((prediction - target).norm() / target.norm())
        assert abs(score - frozen["runs"][name]["101"][f"{sid}|{ref}"]) < 1e-4
        fields.append(prediction[indices].numpy())
        rmse = (prediction - target).square().mean((1, 2)).sqrt() * stats["scale"]
        print(name, score, "frame RMSE:", rmse[indices].tolist())
    fields = np.stack(fields) * stats["scale"] + stats["offset"]
    errors = np.abs(fields[1:] - fields[0])
    peak = np.abs(fields).max()
    fig, axes = plt.subplots(3, 5, figsize=(7.2, 4.4), layout="constrained")
    labels = ["Boussinesq", "AdamW", "ConFIG", "AdamW abs. error", "ConFIG abs. error"]
    for row, frame in enumerate(frames):
        images = [fields[0, row], fields[1, row], fields[2, row],
                  errors[0, row], errors[1, row]]
        for col, image in enumerate(images):
            ax = axes[row, col]
            if col < 3:
                elevation = ax.imshow(
                    image, cmap="RdBu_r", vmin=-peak, vmax=peak, interpolation="nearest"
                )
            else:
                error = ax.imshow(
                    image,
                    cmap="magma",
                    vmin=0,
                    vmax=errors.max(),
                    interpolation="nearest",
                )
            ax.set(xticks=[], yticks=[])
            if row == 0:
                ax.set_title(labels[col], fontsize=8)
            if col == 0:
                ax.set_ylabel(f"Frame {frame}", rotation=0, ha="right", va="center")
    fig.colorbar(
        elevation, ax=axes[:, :3], shrink=0.8, label="Elevation (benchmark units)"
    )
    fig.colorbar(error, ax=axes[:, 3:], shrink=0.9, label="Absolute error")
    fig.savefig(OUT / "validation_fields.pdf", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(
        {
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    ):
        curves, retained = trajectories()
        convergence(curves, retained)
        paired_seeds(retained)
        spatial_example()
