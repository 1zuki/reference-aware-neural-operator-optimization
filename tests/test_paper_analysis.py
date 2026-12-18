from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from scripts.build_paper_analysis import (
    collect_preregistered,
    collect_robust_loss,
    figure_geometry,
    model_contract_comparisons,
    paired_summary,
    parent_nearest_reference_context,
    run_row,
    write_evidence_manifest,
)


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _history(*, forward_passes: float, backward_passes: float) -> list[dict]:
    return [
        {
            "epoch": 1,
            "train": {
                "examples": 10.0,
                "optimizer_steps": 2.0,
                "forward_passes": forward_passes,
                "backward_passes": backward_passes,
                "wall_time_s": 1.0,
            },
            "val": {"rel_l2": 0.5},
        }
    ]


def test_run_row_uses_selected_checkpoint_metrics_not_history_minimum(tmp_path: Path) -> None:
    run_dir = tmp_path / "seed_18"
    run_dir.mkdir()
    _write_json(
        run_dir / "history.json",
        [
            {"epoch": 1, "train": {}, "val": {"rel_l2": 0.50}},
            {"epoch": 2, "train": {}, "val": {"rel_l2": 0.45}},
            {"epoch": 3, "train": {}, "val": {"rel_l2": 0.30}},
        ],
    )
    torch.save(
        {
            "epoch": 2,
            "metrics": {
                "epoch": 2,
                "train": {},
                "val": {
                    "rel_l2": 0.45,
                    "reference_0_rel_l2": 0.45,
                    "reference_1_rel_l2": 0.46,
                    "reference_2_rel_l2": 0.47,
                },
            },
        },
        run_dir / "best.pt",
    )

    row = run_row(
        run_dir,
        block="model_contract",
        condition="conditioned",
        role="model_control",
        source_artifact=tmp_path / "review.json",
        evidence_class="test_fixture",
    )

    assert row["best_epoch"] == 2
    assert row["checkpoint_epoch"] == 2
    assert row["selected_epoch_source"] == "best_checkpoint"
    assert row["rel_l2"] == pytest.approx(0.45)
    assert row["metric_space"] == "normalized_target_coordinates"


def test_run_row_preserves_interrupted_retry_after_completed_artifact(
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "seed_67"
    run_dir.mkdir()
    _write_json(run_dir / "history.json", _history(forward_passes=4, backward_passes=4))
    _write_json(
        run_dir / "run_status.json",
        {
            "status": "completed",
            "status_basis": "validated_terminal_artifacts",
            "latest_attempt_status": "interrupted",
            "latest_attempt_error_type": "KeyboardInterrupt",
            "latest_attempt_started_at": "2026-11-10T14:32:26.632709+00:00",
            "latest_attempt_finished_at": "2026-11-10T14:32:28.729205+00:00",
        },
    )
    torch.save(
        {
            "epoch": 148,
            "metrics": {
                "epoch": 148,
                "train": {},
                "val": {"rel_l2": 0.25},
            },
        },
        run_dir / "best.pt",
    )

    row = run_row(
        run_dir,
        block="model_contract",
        condition="independent",
        role="model_control",
        source_artifact=tmp_path / "review.json",
        evidence_class="test_fixture",
        reviewed_status="completed",
    )

    assert row["status_current"] == "completed"
    assert row["status_reviewed"] == "completed"
    assert row["status_discrepancy"] is False
    assert row["status_basis"] == "validated_terminal_artifacts"
    assert row["latest_attempt_status"] == "interrupted"
    assert row["latest_attempt_error_type"] == "KeyboardInterrupt"
    assert row["latest_attempt_started_at"] == "2026-11-10T14:32:26.632709+00:00"
    assert row["latest_attempt_finished_at"] == "2026-11-10T14:32:28.729205+00:00"
    assert row["run_status_path"].endswith("run_status.json")


def test_robust_loss_delta_uses_matched_equal_scalarization_baseline(tmp_path: Path) -> None:
    candidate_history = tmp_path / "robust_history.json"
    _write_json(candidate_history, _history(forward_passes=10, backward_passes=10))
    baseline_history = tmp_path / "matched_history.json"
    _write_json(baseline_history, _history(forward_passes=10, backward_passes=10))
    artifact = tmp_path / "robust.json"
    _write_json(
        artifact,
        {
            "protocol": {"epochs": 4},
            "results": [
                {
                    "condition": "pareto_alpha_1",
                    "seed": 18,
                    "history_path": str(baseline_history),
                    "best_val": {
                        "mean_reference_rel_l2": 0.9816,
                        "rel_l2": 0.9810,
                        "worst_reference_rel_l2": 0.9853738,
                    },
                },
                {
                    "condition": "worst_reference",
                    "seed": 18,
                    "best_epoch": 3,
                    "history_path": str(candidate_history),
                    "best_val": {
                        "mean_reference_rel_l2": 0.9855,
                        "rel_l2": 0.9848,
                        "worst_reference_rel_l2": 0.9890806,
                    },
                },
            ],
        },
    )
    rows: list[dict] = []

    collect_robust_loss(rows, artifact)

    assert len(rows) == 1
    assert rows[0]["matched_baseline_condition"] == "pareto_alpha_1"
    assert rows[0]["delta_worst_reference_rel_l2_vs_baseline"] == pytest.approx(
        0.0037068
    )
    assert rows[0]["train_backward_passes_ratio_vs_baseline"] == pytest.approx(1.0)


def test_preregistered_collector_reads_forward_and_backward_counts_independently(
    tmp_path: Path,
) -> None:
    baseline_dir = tmp_path / "baseline" / "seed_18"
    candidate_dir = tmp_path / "candidate" / "seed_18"
    _write_json(baseline_dir / "history.json", _history(forward_passes=1904, backward_passes=1904))
    _write_json(candidate_dir / "history.json", _history(forward_passes=1904, backward_passes=5712))
    artifact = tmp_path / "preregistered.json"
    _write_json(
        artifact,
        {
            "runs": [
                {
                    "seed": 18,
                    "baseline_selected_epoch": 4,
                    "candidate_selected_epoch": 4,
                    "baseline_path": str(baseline_dir),
                    "candidate_path": str(candidate_dir),
                    "metrics": {
                        "mean_reference_rel_l2": {"baseline": 0.32, "candidate": 0.318},
                        "worst_reference_rel_l2": {"baseline": 0.35, "candidate": 0.348},
                        "rel_l2": {"baseline": 0.33, "candidate": 0.328},
                    },
                }
            ]
        },
    )
    rows: list[dict] = []

    collect_preregistered(rows, artifact)

    candidate = next(row for row in rows if row["condition"] == "proposal_blend")
    baseline = next(row for row in rows if row["condition"] == "baseline")
    assert candidate["train_forward_passes"] == 1904
    assert candidate["train_backward_passes"] == 5712
    assert baseline["train_forward_passes"] == 1904
    summary = paired_summary(rows, "optimizer_preregistered_replication")
    assert summary["worst"]["mean"] == pytest.approx(-0.002)
    assert summary["cost"]["mean"] == pytest.approx(3.0)


def test_prior_test_context_is_source_bound_and_figure_labels_split(tmp_path: Path) -> None:
    source = tmp_path / "primary_equal_updates.json"
    models = {}
    for seed, fractions in {
        18: (0.54, 0.35, 0.11),
        36: (0.55, 0.32, 0.13),
        67: (0.57, 0.32, 0.11),
    }.items():
        models[f"anonymous_equal_s{seed}"] = {
            "nearest_reference_identity_frequency": {
                reference: {"fraction": value}
                for reference, value in zip(
                    ("hydrostatic", "muscl_hr", "boussinesq"), fractions
                )
            }
        }
    _write_json(
        source,
        {
            "evaluation_type": "pooled_reference_ablation",
            "num_paired_scenarios": 2500,
            "reference_datasets": {
                "hydrostatic": "data/processed/hydrostatic/test",
                "muscl_hr": "data/processed/muscl_hr/test",
                "boussinesq": "data/processed/boussinesq/test",
            },
            "models": models,
        },
    )

    context = parent_nearest_reference_context(source)
    assert context["split"] == "prior_parent_test"
    assert context["scenario_count_per_seed"] == 2500
    assert context["raw_test_data_opened"] is False
    assert context["fractions"]["hydrostatic"] == pytest.approx(0.5533333333)

    geometry = {
        "sample_count": 512,
        "sample_distributions": {
            name: {
                "quantiles": {"0.1": 0.1, "0.25": 0.2, "0.5": 0.3, "0.75": 0.4, "0.9": 0.5}
            }
            for name in ("hydrostatic-muscl_hr", "hydrostatic-boussinesq", "muscl_hr-boussinesq")
        },
        "anonymous_nearest_reference_prior_test": context,
        "pair_diagnostic_full_validation": {
            "muscl_hr_boussinesq_rmse": 0.003,
            "muscl_hr_boussinesq_median_mse": 0.000001,
            "muscl_hr_boussinesq_p95_mse": 0.00001,
        },
    }
    figure = tmp_path / "figure_1.svg"
    figure_geometry(geometry, figure)
    figure_text = figure.read_text(encoding="utf-8")
    assert "PRIOR PARENT TEST" in figure_text
    assert "2,500 scenarios/seed" in figure_text
    assert "current validation scenarios" in figure_text


def test_model_contract_comparisons_are_seed_paired() -> None:
    rows = []
    for seed, anonymous, conditioned in (
        (18, 0.30, 0.25),
        (36, 0.31, 0.26),
        (67, 0.29, 0.24),
    ):
        for condition, rel_l2 in (("anonymous", anonymous), ("conditioned", conditioned)):
            rows.append(
                {
                    "block": "model_contract",
                    "condition": condition,
                    "seed": seed,
                    "rel_l2": rel_l2,
                    "worst_reference_rel_l2": rel_l2 + 0.03,
                }
            )

    comparisons = model_contract_comparisons(rows)

    result = comparisons["anonymous"]["global"]
    assert result["n"] == 3
    assert result["mean"] == pytest.approx(-0.05)
    assert result["ci95"][1] < 0


def test_evidence_manifest_distinguishes_prior_test_from_fresh_test(tmp_path: Path) -> None:
    output_dir = tmp_path / "analysis"
    parent_summary = tmp_path / "parent" / "primary_equal_updates.json"

    write_evidence_manifest(output_dir, parent_summary)

    manifest = json.loads((output_dir / "evidence_manifest.json").read_text())
    assert manifest["fresh_test_access"] == "closed"
    assert manifest["prior_test_context"]["raw_test_data_opened"] is False
    assert "prior 2,500-scenario test split" in manifest["sources"]["E11"]["role"]
    assert manifest["sources"]["E12"]["path"] == "results/evidence/PREREGISTERED_PROPOSAL_BLEND_COMPARISON.json"
