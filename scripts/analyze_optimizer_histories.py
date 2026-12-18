"""Replay validation selection at fixed backward and step budgets, without training."""

import csv
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "experiments/published_optimizers_256"
TABLES = ROOT / "paper/elsevier/tables"


def select(history):
    best = history[0]
    for row in history[1:]:
        if row["val"]["rel_l2"] < best["val"]["rel_l2"] - 0.0001:
            best = row
    return best


def main():
    rows = []
    initial = {}
    for path in sorted(RUNS.glob("*/seed_*/result.json")):
        run = json.loads(path.read_text())
        name, seed = run["condition"], run["seed"]
        digest = run["initial_model_sha256"]
        assert digest and initial.setdefault(seed, digest) == digest
        history = json.loads(path.with_name("history.json").read_text())
        assert [r["epoch"] for r in history] == list(range(1, 257))
        passes = 476 if name == "adamw" else 1428
        assert all(r["train"]["backward_passes"] == passes for r in history)
        best = select(history)
        assert best["epoch"] == run["best_epoch"] and best["val"] == run["best_val"]
        capped = select(history[:121856 // passes])
        diagnostic = path.with_name("diagnostics.jsonl")
        if diagnostic.exists():
            with diagnostic.open() as stream:
                device = json.loads(next(stream))["device"]["gpu_name"]
        else:
            assert seed in (36, 67)
            device = "Desktop (campaign record)"
        row = dict(optimizer=name, seed=seed, device=device,
                   seconds=run["resources"]["wall_time_s"] / 256,
                   cap_epoch=capped["epoch"], best_epoch=best["epoch"],
                   cap=capped["val"]["worst_reference_rel_l2"],
                   selected=best["val"]["worst_reference_rel_l2"],
                   final=history[-1]["val"]["worst_reference_rel_l2"])
        for key in ("pcgrad_projections", "config_conflicting_tasks",
                    "config_system_residual", "cagrad_weight_0",
                    "cagrad_weight_1", "cagrad_weight_2"):
            if key in history[0]["train"]:
                row[key] = mean(r["train"][key] for r in history)
        if name == "pcgrad_adamw":
            for start in (0, 224):
                row[f"projections_from_{start+1}"] = mean(
                    r["train"]["pcgrad_projections"] for r in history[start:start+32])
        rows.append(row)
    assert len({(r["optimizer"], r["seed"]) for r in rows}) == len(rows) == 26
    with (TABLES / "optimizer_history_audit.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, dict.fromkeys(k for r in rows for k in r),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
