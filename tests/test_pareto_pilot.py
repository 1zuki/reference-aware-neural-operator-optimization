from __future__ import annotations

from scripts.run_pareto_pilot import _merge_results


def test_pareto_pilot_merges_seed_summaries_without_dropping_previous_runs():
    previous = [{"alpha": 1.0, "seed": 18, "value": "old"}]
    current = [{"alpha": 1.0, "seed": 36, "value": "new"}]
    merged = _merge_results(previous, current)
    assert [(row["alpha"], row["seed"]) for row in merged] == [(1.0, 18), (1.0, 36)]
