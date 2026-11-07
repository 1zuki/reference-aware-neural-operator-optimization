#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.config import load_config, load_yaml, save_config

DEFAULT_MANIFEST = ROOT / "configs/experiment/gate_a_parent_trainval_suite.yaml"
DEFAULT_GENERATED_ROOT = ROOT / "configs/generated"
EXPECTED_SEEDS = (18, 36, 67)


@dataclass(frozen=True)
class PreparedGateARun:
    label: str
    config_path: str
    output_dir: str
    control: str
    seed: int


@dataclass(frozen=True)
class PreparedGateASuite:
    suite_id: str
    generated_dir: str
    runs_file: str
    runs: tuple[PreparedGateARun, ...]


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(f"{name} must be a mapping")
    return dict(value)


def _relative_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _path_within_root(root: Path, raw_path: str) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else root / path


def _validate_split_path(raw_path: Any, expected_split: str, name: str) -> str:
    value = str(raw_path).strip()
    if not value:
        raise ValueError(f"{name} must not be empty")
    parts = Path(value).parts
    if (
        Path(value).name != expected_split
        or any(part.casefold() == "test" for part in parts)
        or ".." in parts
    ):
        raise ValueError(
            f"{name} must point to the {expected_split!r} split only, got {value!r}"
        )
    return value


def _validate_base_config(
    config: dict[str, Any],
    *,
    control: dict[str, Any],
    root: Path,
    check_data: bool,
) -> tuple[str, str]:
    data = _mapping(config.get("data"), f"{control['name']}.data")
    train_path = _validate_split_path(
        data.get("train_path"), "train", f"{control['name']}.data.train_path"
    )
    val_path = _validate_split_path(
        data.get("val_path"), "val", f"{control['name']}.data.val_path"
    )
    if train_path == val_path:
        raise ValueError(f"{control['name']} train and validation paths must differ")
    if check_data:
        for path_text in (train_path, val_path):
            path = _path_within_root(root, path_text)
            if not path.is_dir():
                raise FileNotFoundError(path)

    model = _mapping(config.get("model"), f"{control['name']}.model")
    if str(model.get("name", "")).lower() != str(control["model_name"]).lower():
        raise ValueError(
            f"{control['name']} model mismatch: expected {control['model_name']!r}, "
            f"observed {model.get('name')!r}"
        )
    train = _mapping(config.get("train"), f"{control['name']}.train")
    expected_training = {
        "epochs": 256,
        "max_train_batches": 157,
        "loss": "horizon_weighted_mse",
    }
    for key, expected in expected_training.items():
        if train.get(key) != expected:
            raise ValueError(
                f"{control['name']} training contract mismatch for {key}: "
                f"expected={expected!r}, observed={train.get(key)!r}"
            )
    if int(data.get("batch_size", 0)) != 21:
        raise ValueError(f"{control['name']} must use matched batch size 21")
    if int(data.get("diagnostic_batch_size", 0)) != 6:
        raise ValueError(f"{control['name']} must use diagnostic batch size 6")
    for key in data:
        if "test" in str(key).lower():
            raise ValueError(
                f"{control['name']} data contract contains test field {key!r}"
            )
    return train_path, val_path


def prepare_suite(
    manifest_path: str | Path,
    generated_root: str | Path,
    *,
    root: Path = ROOT,
    check_data: bool = True,
) -> PreparedGateASuite:
    manifest_path = Path(manifest_path)
    if not manifest_path.is_absolute():
        manifest_path = root / manifest_path
    manifest = _mapping(load_yaml(manifest_path), "manifest")
    if int(manifest.get("schema_version", -1)) != 1:
        raise ValueError("unsupported Gate A suite schema_version")
    suite_id = str(manifest.get("suite_id", "")).strip()
    if not suite_id:
        raise ValueError("suite_id must not be empty")
    seeds = tuple(int(seed) for seed in manifest.get("seeds", ()))
    if seeds != EXPECTED_SEEDS:
        raise ValueError(f"Gate A seeds must be {EXPECTED_SEEDS}, got {seeds}")
    expected = _mapping(manifest.get("expected"), "expected")
    expected_data = _mapping(expected.get("data"), "expected.data")
    expected_train = _mapping(expected.get("train"), "expected.train")
    controls = manifest.get("controls")
    if not isinstance(controls, list) or len(controls) != 4:
        raise ValueError("Gate A suite must define four controls")

    generated_root = Path(generated_root)
    generated_dir = generated_root / suite_id
    if not generated_dir.is_absolute():
        generated_dir = root / generated_dir
    generated_dir.mkdir(parents=True, exist_ok=True)
    output_root = str(manifest.get("output_root", "")).strip()
    if not output_root or "test" in Path(output_root).parts:
        raise ValueError("output_root must be a non-test experiment directory")
    output_root_path = Path(output_root)
    if output_root_path.is_absolute() or ".." in output_root_path.parts:
        raise ValueError("output_root must stay within the repository")

    runs: list[PreparedGateARun] = []
    labels: set[str] = set()
    control_names: set[str] = set()
    output_dirs: set[str] = set()
    for raw_control in controls:
        control = _mapping(raw_control, "control")
        name = str(control.get("name", "")).strip()
        if not name or name in control_names:
            raise ValueError(f"invalid or duplicate control name: {name!r}")
        control_names.add(name)
        base_config = Path(str(control.get("config", "")))
        base_config = base_config if base_config.is_absolute() else root / base_config
        if not base_config.is_file():
            raise FileNotFoundError(base_config)
        config = load_config(base_config)
        train_path, val_path = _validate_base_config(
            config, control=control, root=root, check_data=check_data
        )
        for section, section_expected in (
            ("data", expected_data),
            ("train", expected_train),
        ):
            observed_section = _mapping(config.get(section), f"{name}.{section}")
            for key, expected_value in section_expected.items():
                observed = observed_section.get(key)
                if observed != expected_value:
                    raise ValueError(
                        f"{name} contract mismatch for {section}.{key}: "
                        f"expected={expected_value!r}, observed={observed!r}"
                    )
        output_subdir = str(control.get("output_subdir", "")).strip()
        if not output_subdir or "test" in Path(output_subdir).parts:
            raise ValueError(f"{name} output_subdir must be non-test")
        output_subdir_path = Path(output_subdir)
        if output_subdir_path.is_absolute() or ".." in output_subdir_path.parts:
            raise ValueError(f"{name} output_subdir must stay within output_root")
        for seed in seeds:
            label = f"{name}_seed_{seed}"
            output_dir = Path(output_root) / output_subdir / f"seed_{seed}"
            output_text = output_dir.as_posix()
            if label in labels or output_text in output_dirs:
                raise ValueError(f"duplicate Gate A run identity: {label}")
            resolved_output = _path_within_root(root, output_text)
            if resolved_output.exists() and any(resolved_output.iterdir()):
                raise FileExistsError(
                    f"Refusing to prepare an occupied run directory: {resolved_output}"
                )
            labels.add(label)
            output_dirs.add(output_text)
            run_config = deepcopy(config)
            run_config["seed"] = seed
            run_config["output_dir"] = output_text
            run_config["gate_a_suite"] = {
                "suite_id": suite_id,
                "control": name,
                "seed": seed,
                "train_path": train_path,
                "val_path": val_path,
                "test_access": "forbidden",
                "source_config": _relative_path(base_config, root),
            }
            config_path = generated_dir / f"{label}.yaml"
            save_config(run_config, config_path)
            runs.append(
                PreparedGateARun(
                    label=label,
                    config_path=_relative_path(config_path, root),
                    output_dir=output_text,
                    control=name,
                    seed=seed,
                )
            )

    runs_file = generated_dir / "runs.tsv"
    runs_file.write_text(
        "".join(
            f"{run.label}\t{run.config_path}\t{run.output_dir}\t{run.seed}\n"
            for run in runs
        ),
        encoding="utf-8",
    )
    summary = {
        "suite_id": suite_id,
        "run_count": len(runs),
        "seeds": list(seeds),
        "test_access": "forbidden",
        "runs": [asdict(run) for run in runs],
    }
    (generated_dir / "suite_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return PreparedGateASuite(
        suite_id=suite_id,
        generated_dir=_relative_path(generated_dir, root),
        runs_file=_relative_path(runs_file, root),
        runs=tuple(runs),
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare the train/validation-only Gate A control suite"
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--generated-root", type=Path, default=DEFAULT_GENERATED_ROOT)
    parser.add_argument(
        "--skip-data-check",
        action="store_true",
        help="Prepare configs before external parent data is mounted",
    )
    args = parser.parse_args()
    suite = prepare_suite(
        args.manifest,
        args.generated_root,
        check_data=not args.skip_data_check,
    )
    print(
        f"[gate-a-suite] prepared {len(suite.runs)} train/validation-only runs "
        f"under {suite.generated_dir}"
    )
    print(f"[gate-a-suite] run list: {suite.runs_file}")
    print("[gate-a-suite] no jobs submitted and no test data opened")


if __name__ == "__main__":
    main()
