from __future__ import annotations

from scripts.run_spectral_pilot import _merge_results


def test_spectral_pilot_merges_condition_seed_results():
    previous = [{"condition": "baseline", "seed": 18}]
    current = [{"condition": "spectral", "seed": 18}]
    merged = _merge_results(previous, current)
    assert [(row["condition"], row["seed"]) for row in merged] == [
        ("baseline", 18),
        ("spectral", 18),
    ]
