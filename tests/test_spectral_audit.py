from __future__ import annotations

import numpy as np

from scripts.audit_spectral_bundle import main


def test_spectral_audit_cli_writes_report(tmp_path, monkeypatch):
    bundle = tmp_path / "train.npz"
    output = tmp_path / "report.json"
    np.savez(
        bundle,
        inputs=np.zeros((2, 1, 8, 8), dtype=np.float32),
        targets=np.zeros((2, 1, 1, 8, 8), dtype=np.float32),
        predictions=np.zeros((2, 1, 1, 8, 8), dtype=np.float32),
        reference_names=np.asarray(("one",), dtype=object),
        scenario_id=np.asarray(("a", "b"), dtype=object),
        metadata=np.asarray([{"split": "train"}], dtype=object),
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "audit_spectral_bundle",
            "--bundle",
            str(bundle),
            "--split",
            "train",
            "--output",
            str(output),
        ],
    )
    main()
    assert output.is_file()
