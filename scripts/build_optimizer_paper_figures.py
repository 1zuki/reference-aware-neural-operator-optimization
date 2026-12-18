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


def load_rows() -> list[dict]:
    rows = []
    for path in sorted(RUNS.glob("*/*/result.json")):
        data = json.loads(path.read_text())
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
        writer = csv.DictWriter(f, fieldnames=fields)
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
        writer = csv.DictWriter(f, fieldnames=summary_fields)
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
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    colors = plt.get_cmap("tab10")(np.linspace(0.05, 0.85, len(ORDER)))
    for color, condition in zip(colors, ORDER):
        group = grouped[condition]
        x = np.mean([r["wall_time_h"] for r in group])
        y = np.mean([r["worst_rel_l2"] for r in group])
        ax.scatter(x, y, s=90, color=color, label=LABELS[condition], edgecolor="white", linewidth=0.8)
    ax.set_xlabel("Measured training time for 256 epochs (h)")
    ax.set_ylabel("Mean worst-reference relative $L_2$")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, frameon=False, ncol=2)
    fig.tight_layout()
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
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "reference_specific_metrics.pdf")
    fig.savefig(OUT / "reference_specific_metrics.png", dpi=220)
    plt.close(fig)


def plot_runtime_platforms(rows: list[dict]) -> None:
    # These are measured campaign strata, not a controlled hardware benchmark.
    platform_order = ["RTX 4050 Laptop GPU", "RTX 5070 Ti", "NVIDIA H200 MIG 1g.18gb"]
    platform_labels = ["RTX 4050\nLaptop", "RTX 5070 Ti\nDesktop", "H200\n1g.18gb MIG"]
    grouped = defaultdict(list)
    for row in rows:
        diagnostic = RUNS / row["optimizer"] / f"seed_{row['seed']}" / "diagnostics.jsonl"
        if diagnostic.is_file():
            device = json.loads(diagnostic.open().readline())["device"]["gpu_name"]
            grouped[device].append(row)
    x = np.arange(len(platform_order))
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    for offset, condition, color in [(-0.24, "adamw", "#4c78a8"), (0.0, "config_adamw", "#f58518"), (0.24, "pcgrad_adamw", "#54a24b")]:
        values = []
        for platform in platform_order:
            values.append(np.mean([r["seconds_per_epoch"] for r in grouped[platform] if r["optimizer"] == condition]) if [r for r in grouped[platform] if r["optimizer"] == condition] else np.nan)
        ax.bar(x + offset, values, 0.24, label=LABELS[condition])
    ax.set_xticks(x, platform_labels)
    ax.set_ylabel("Observed seconds per epoch")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, fontsize=8)
    ax.text(0.02, 0.98, "End-to-end wall time; platform and loader settings are part of the measurement.",
            transform=ax.transAxes, va="top", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "runtime_platforms.pdf")
    fig.savefig(OUT / "runtime_platforms.png", dpi=220)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    assert len(rows) == 26, f"expected 26 completed campaign runs, found {len(rows)}"
    write_tables(rows)
    plot_quality_cost(rows)
    plot_reference_metrics(rows)
    plot_runtime_platforms(rows)


if __name__ == "__main__":
    main()
