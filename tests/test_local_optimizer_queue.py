from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path


def test_local_queue_runs_only_seed18_and_both_metric_controls(tmp_path):
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    script = scripts / "run_core_optimizer_suite.sh"
    shutil.copyfile(Path("scripts/run_core_optimizer_suite.sh"), script)
    python = tmp_path / ".venv/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text(
        "#!/usr/bin/env python3\nimport json,sys\n"
        'with open("calls.jsonl","a") as f: f.write(json.dumps(sys.argv[1:])+"\\n")\n'
    )
    python.chmod(0o755)
    subprocess.run(["bash", str(script)], check=True, capture_output=True)
    calls = [
        json.loads(line) for line in (tmp_path / "calls.jsonl").read_text().splitlines()
    ]
    jobs = calls[:-1]
    assert len(jobs) == 4
    assert [a[a.index("--condition") + 1] for a in jobs] == [
        "pcgrad_adamw",
        "config_adamw",
        "cagrad_adam",
        "cagrad_madam_adam",
    ]
    assert all(a[a.index("--seed") + 1] == "18" and "--resume" in a for a in jobs)
    assert "scripts/summarize_optimizer_evaluation.py" in calls[-1]


def test_local_queue_rejects_unknown_arguments():
    result = subprocess.run(
        ["bash", "scripts/run_core_optimizer_suite.sh", "--all-seeds"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "Usage:" in result.stderr
