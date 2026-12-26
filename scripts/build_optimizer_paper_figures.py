#!/usr/bin/env python3
"""Build manuscript figures from completed published-optimizer runs."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "experiments/published_optimizers_256"
PARENT_RUNS = ROOT / "experiments/cagrad_parent_256"
OUT = ROOT / "paper/elsevier/figures"
TABLES = ROOT / "paper/elsevier/tables"

LABELS = {
    "adamw": "AdamW",
    "cagrad_adamw": "CAGrad--AdamW",
    "pcgrad_adamw": "PCGrad--AdamW",
    "config_adamw": "ConFIG--AdamW",
    "cagrad_adam": "CAGrad--Adam",
    "cagrad_madam_adam": "CAGrad--MAdam--Adam",
}
ORDER = list(LABELS)
STYLES = {
    "adamw": ("AdamW", "#0072B2", "o"),
    "config_adamw": ("ConFIG", "#D55E00", "D"),
    "cagrad_adamw": ("CAGrad", "#00865F", "s"),
    "cagrad_adam": ("CAGrad + Adam", "#332288", "P"),
    "pcgrad_adamw": ("PCGrad", "#984EA3", "^"),
    "cagrad_madam_adam": ("CAGrad + MAdam", "#B8860B", "v"),
}


def load_rows() -> list[dict]:
    rows = []
    paths = sorted(RUNS.glob("*/*/result.json"))
    for condition in ("adamw", "cagrad_adamw"):
        parent = PARENT_RUNS / condition / "seed_18" / "history.json"
        if parent.is_file() and not (RUNS / condition / "seed_18" / "result.json").is_file():
            paths.append(parent)
    for path in paths:
        if path.name == "result.json":
            data = json.loads(path.read_text())
        else:
            history = json.loads(path.read_text())
            if [row["epoch"] for row in history] != list(range(1, 257)):
                raise ValueError(f"Incomplete 256-epoch history: {path}")
            best = history[0]
            for row in history[1:]:
                if row["val"]["rel_l2"] < best["val"]["rel_l2"] - 1e-4:
                    best = row
            data = {
                "best_epoch": best["epoch"],
                "best_val": best["val"],
                "resources": {
                    "optimizer_steps": sum(row["train"]["optimizer_steps"] for row in history),
                    "backward_passes": sum(row["train"]["backward_passes"] for row in history),
                    "wall_time_s": sum(row["train"]["wall_time_s"] for row in history),
                },
            }
        val = data["best_val"]
        resources = data["resources"]
        condition = path.parts[-3]
        rows.append(
            {
                "optimizer": condition,
                "label": LABELS[condition],
                "seed": int(path.parts[-2].split("_")[-1]),
                "best_epoch": data["best_epoch"],
                "mean_rel_l2": val["mean_reference_rel_l2"],
                "worst_rel_l2": val["worst_reference_rel_l2"],
                "hydrostatic_rel_l2": val["reference_0_rel_l2"],
                "muscl_hr_rel_l2": val["reference_1_rel_l2"],
                "boussinesq_rel_l2": val["reference_2_rel_l2"],
                "optimizer_steps": resources["optimizer_steps"],
                "backward_passes": resources["backward_passes"],
                "wall_time_h": resources["wall_time_s"] / 3600.0,
                "seconds_per_epoch": resources["wall_time_s"] / 256.0,
            }
        )
    return rows


def write_tables(rows: list[dict]) -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    fields = [
        "optimizer", "seed", "best_epoch", "mean_rel_l2", "worst_rel_l2",
        "hydrostatic_rel_l2", "muscl_hr_rel_l2", "boussinesq_rel_l2",
        "optimizer_steps", "backward_passes", "wall_time_h",
    ]
    with (TABLES / "published_optimizer_results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows({k: row[k] for k in fields} for row in rows)

    grouped = defaultdict(list)
    for row in rows:
        grouped[row["optimizer"]].append(row)
    summary_fields = [
        "optimizer", "n", "mean_of_mean_rel_l2", "mean_of_worst_rel_l2",
        "mean_wall_time_h", "backward_per_step", "mean_seconds_per_epoch",
    ]
    with (TABLES / "published_optimizer_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields, lineterminator="\n")
        writer.writeheader()
        for condition in ORDER:
            group = grouped[condition]
            writer.writerow({
                "optimizer": condition,
                "n": len(group),
                "mean_of_mean_rel_l2": np.mean([r["mean_rel_l2"] for r in group]),
                "mean_of_worst_rel_l2": np.mean([r["worst_rel_l2"] for r in group]),
                "mean_wall_time_h": np.mean([r["wall_time_h"] for r in group]),
                "backward_per_step": np.mean([r["backward_passes"] / r["optimizer_steps"] for r in group]),
                "mean_seconds_per_epoch": np.mean([r["seconds_per_epoch"] for r in group]),
            })


def plot_quality_cost(rows: list[dict]) -> None:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["optimizer"]].append(row)
    fig, ax = plt.subplots(figsize=(7.2, 4.4), layout="constrained")
    for condition in ORDER:
        _, color, marker = STYLES[condition]
        group = grouped[condition]
        x = np.mean([r["wall_time_h"] for r in group])
        y = np.mean([r["worst_rel_l2"] for r in group])
        # The two CAGrad means nearly coincide; outline the second without shifting it.
        if condition == "cagrad_adam":
            ax.scatter(x, y, s=180, marker=marker, facecolors="none", edgecolors=color,
                       label="CAGrad–Adam", linewidth=1.3)
        else:
            ax.scatter(x, y, s=70, color=color, marker=marker, label=LABELS[condition].replace("--", "–"),
                       edgecolor="white", linewidth=0.8)
    ax.set_xlabel("Measured training time for 256 epochs (h)")
    ax.set_ylabel("Mean worst-reference relative $L_2$")
    ax.set_xlim(3.5, 12.5)
    ax.set_ylim(0.255, 0.2605)
    ax.set_yticks(np.arange(0.255, 0.2601, 0.001))
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9, frameon=False, ncol=2)
    fig.savefig(OUT / "optimizer_quality_cost.pdf")
    fig.savefig(OUT / "optimizer_quality_cost.png", dpi=220)
    plt.close(fig)


def plot_reference_metrics(rows: list[dict]) -> None:
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["optimizer"]].append(row)
    metrics = ["hydrostatic_rel_l2", "muscl_hr_rel_l2", "boussinesq_rel_l2"]
    labels = ["Hydrostatic", "MUSCL-HR", "Boussinesq"]
    values = np.array([[np.mean([r[m] for r in grouped[c]]) for m in metrics] for c in ORDER])
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    x = np.arange(len(ORDER))
    width = 0.24
    for i, (metric, label) in enumerate(zip(metrics, labels)):
        ax.bar(x + (i - 1) * width, values[:, i], width, label=label)
    ax.set_xticks(x, [LABELS[c] for c in ORDER], rotation=28, ha="right")
    ax.set_ylabel("Mean reference-specific relative $L_2$")
    ax.set_ylim(0.20, 0.275)
    ax.set_yticks(np.arange(0.20, 0.276, 0.01))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "reference_specific_metrics.pdf")
    fig.savefig(OUT / "reference_specific_metrics.png", dpi=220)
    plt.close(fig)


def plot_runtime_platforms() -> None:
    with (TABLES / "optimizer_history_audit.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    devices = {
        "Desktop (campaign record)": ("Desktop", [36, 67]),
        "NVIDIA H200 MIG 1g.18gb": ("H200 MIG 1g.18gb", [101, 137]),
        "NVIDIA GeForce RTX 4050 Laptop GPU": ("RTX 4050 Laptop", [18]),
    }
    assert len(rows) == 28 and {r["device"] for r in rows} == devices.keys()
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.75), sharey=True, layout="constrained")
    for ax, (device, (label, seeds)) in zip(axes, devices.items()):
        for seed, marker, color, dy in zip(seeds, "oD", ["#006a74", "#b74a20"], [-.11, .11]):
            group = [r for r in rows if r["device"] == device and int(r["seed"]) == seed]
            assert len(group) == {18: 6, 36: 5, 67: 5, 101: 6, 137: 6}[seed]
            if seed == 18:
                assert {r["optimizer"] for r in group} == set(ORDER)
            ax.scatter([float(r["seconds"]) for r in group],
                       [ORDER.index(r["optimizer"]) + (dy if len(seeds)>1 else 0) for r in group],
                       marker=marker, color=color, s=24, label=str(seed))
        ax.set_title(label, fontsize=10, weight="bold")
        ax.legend(loc="upper center", ncol=2, frameon=False, fontsize=8,
                  handletextpad=.1, columnspacing=.6)
        ax.set(ylim=(5.5, -1.5), xlim=(0, 335), xticks=[0, 100, 200, 300])
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", color="#dfe5e8")
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
    axes[0].set_yticks(range(6), [LABELS[c].replace("--", "–") for c in ORDER])
    fig.supxlabel("Training seconds per epoch", fontsize=9)
    fig.savefig(OUT / "runtime_platforms.pdf")
    plt.close(fig)


def plot_transfer() -> None:
    root = ROOT / "results/frozen_transfer"
    summary = json.loads((root / "summary.json").read_text())
    assert summary["split"] == "validation"
    stats = json.loads((root / "bootstrap_summary.json").read_text())["comparisons"]
    # CAGrad-Adam duplicates CAGrad-AdamW on every shared control seed.
    methods = ["config_adamw", "cagrad_adamw", "pcgrad_adamw", "cagrad_madam_adam"]
    labels, colors, markers = zip(*(STYLES[c] for c in methods))
    fig = plt.figure(figsize=(7.2, 4.7), layout="constrained")
    a, b, t = fig.subplot_mosaic("AB;TT", height_ratios=[1, 1.25]).values()
    for ax, key, title, n in [(a, "all_validation", "(a) All scenarios", 1000),
                              (b, "iid_high_strength_q75", "(b) High strength", 250)]:
        ax.set_title(title, fontsize=10, loc="left", weight="bold")
        for i, c in enumerate(methods):
            row = stats[c][key]
            assert row["n_scenarios"] == n
            lo, hi = np.array(row["ci95"]) * 1000
            ax.hlines(i, lo, hi, color=colors[i], lw=2)
            ax.scatter(1000*row["mean_delta"], i, color=colors[i], marker=markers[i], s=32)
        ax.set(ylim=(3.5, -.5), xlim=(-12, 6), xticks=[-10, -5, 0, 5])
        ax.set_yticks(range(4), labels if ax is a else [""]*4)
        ax.axvline(0, color=".3", lw=.9)
        ax.set_xlabel(r"Scenario $\Delta$ ($10^{-3}$)", fontsize=9)

    def frames(c):
        runs = summary["results"][c]["all_validation"]["runs"]
        return {r["seed"]: np.array(r["horizon_mean_rel_l2"]) for r in runs}

    control = frames("adamw")
    t.axhline(0, color=".3", lw=.9)
    for i, c in enumerate(methods):
        candidate = frames(c)
        common = sorted(control.keys() & candidate.keys())
        assert common == ([101, 137] if c == methods[-1] else [36, 67, 101, 137])
        diff = np.mean([candidate[s]-control[s] for s in common], axis=0)
        t.plot(range(1, 51), diff*1000, color=colors[i], lw=1.6, label=labels[i],
               marker=markers[i], markevery=(2*i, 8), ms=4)
    t.set_title("(c) Full validation by output frame", fontsize=10, loc="left", weight="bold")
    t.set(xlim=(1, 50), xticks=[1, 10, 20, 30, 40, 50], ylim=(-17.5, 2))
    t.set_xlabel("Output frame", fontsize=9)
    t.set_ylabel(r"Frame $\Delta$ ($10^{-3}$)", fontsize=9)
    t.legend(loc="lower left", frameon=False, fontsize=8)
    for ax in (a, b, t):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(labelsize=9, length=0)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dfe5e8")
    fig.savefig(OUT / "frozen_transfer.pdf")
    fig.savefig(OUT / "frozen_transfer.png", dpi=220)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    assert len(rows) == 28, f"expected 28 completed checkpoint artifacts, found {len(rows)}"
    write_tables(rows)
    plot_quality_cost(rows)
    plot_reference_metrics(rows)
    plot_runtime_platforms()
    plot_transfer()


if __name__ == "__main__":
    main()
