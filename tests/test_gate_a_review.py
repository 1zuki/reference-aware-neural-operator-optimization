from __future__ import annotations

from scripts.review_gate_a import build_review


def _summary() -> dict:
    runs = []
    for seed in (18, 36, 67):
        runs.extend(
            (
                {
                    "control": "conditioned",
                    "seed": seed,
                    "status": "completed",
                    "best_checkpoint_value": 0.30,
                    "best_val": {"rel_l2": 0.30},
                },
                {
                    "control": "independent",
                    "seed": seed,
                    "status": "completed",
                    "best_checkpoint_value": 0.20,
                    "best_val": {"rel_l2": 0.20},
                },
                {
                    "control": "shared_trunk_heads",
                    "seed": seed,
                    "status": "completed",
                    "best_checkpoint_value": 0.25,
                    "best_val": {"rel_l2": 0.25},
                },
            )
        )
    resources = {
        "completed_train_wall_time_s": 10.0,
        "completed_validation_wall_time_s": 2.0,
        "completed_optimizer_diagnostic_wall_time_s": 1.0,
        "observed_peak_process_rss_bytes": 100.0,
    }
    return {
        "suite_id": "gate_a_parent_trainval",
        "runs": runs,
        "controls": [
            {"control": control, "resource_totals": resources}
            for control in ("conditioned", "independent", "shared_trunk_heads")
        ],
    }


def test_gate_a_review_uses_seed_paired_differences() -> None:
    review = build_review(
        _summary(), {"valid": True, "final_ready": True, "artifacts": []}
    )
    assert review["final_ready"]
    assert review["decision_support"]["verdict"] == "supports_gate_a_followup"
    overall = [
        item
        for item in review["comparisons"]
        if item["metric"] == "best_checkpoint_value"
    ]
    assert {item["comparator"] for item in overall} == {
        "independent",
        "shared_trunk_heads",
    }
    assert all(item["n"] == 3 for item in overall)
    assert all(item["positive_fraction"] == 1.0 for item in overall)
