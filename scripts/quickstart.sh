#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
python scripts/make_synthetic_dataset.py --output-dir data/synthetic
python scripts/train.py --config configs/experiment/smoke.yaml --device cpu
