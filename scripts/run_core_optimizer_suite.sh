#!/usr/bin/env bash
# Laptop seed-18 feasibility/confirmation runs; remaining seeds belong to server.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
wait_active=false
if [[ "${1:-}" == --wait-active ]]; then
  wait_active=true
  shift
fi
if (( $# )); then
  echo 'Usage: run_core_optimizer_suite.sh [--wait-active]' >&2
  exit 2
fi
mkdir -p experiments/published_optimizers_256
exec 9>experiments/published_optimizers_256/.core-suite.lock
if "$wait_active"; then
  echo 'Waiting for the existing local job to release the suite lock.'
  flock 9
else
  flock -n 9 || { echo 'Another local optimizer suite owns this output root.' >&2; exit 1; }
fi
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for condition in pcgrad_adamw config_adamw cagrad_adam cagrad_madam_adam; do
  echo "[local-suite] run/resume $condition seed 18"
  .venv/bin/python -u scripts/run_optimizer_evaluation.py \
    --execute --condition "$condition" --seed 18 --device cuda --resume \
    --reuse-root experiments/cagrad_parent_256 9>&-
done
.venv/bin/python scripts/summarize_optimizer_evaluation.py \
  --reuse-root experiments/cagrad_parent_256 \
  --output experiments/published_optimizers_256/summary.json 9>&-
