from __future__ import annotations

import json

from scripts.run_reference_gradient_pilot import _merge_results
from scripts.run_reference_gradient_pilot import _completed_run_reason


def test_reference_gradient_pilot_merges_seed_summaries_without_dropping_runs():
    previous = [{"condition": "baseline", "seed": 18, "value": "old"}]
    current = [{"condition": "gated_reference_gradient", "seed": 36, "value": "new"}]

    merged = _merge_results(previous, current)

    assert [(row["condition"], row["seed"]) for row in merged] == [
        ("baseline", 18),
        ("gated_reference_gradient", 36),
    ]


def test_reference_gradient_pilot_detects_completed_runs_for_resume(tmp_path):
    output = tmp_path / "run"
    output.mkdir()
    (output / "run_status.json").write_text(
        json.dumps({"status": "completed"}), encoding="utf-8"
    )

    assert _completed_run_reason(output, epoch_horizon=4) == "run_status_completed"
