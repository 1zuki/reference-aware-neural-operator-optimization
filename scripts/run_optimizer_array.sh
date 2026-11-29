#!/usr/bin/env bash
# Submit with your allocation's resource flags; this script never calls sbatch.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
: "${SLURM_ARRAY_TASK_ID:?Set the declared evaluation job index}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
exec "${EVALUATION_PYTHON:-.venv/bin/python}" -u scripts/run_optimizer_evaluation.py \
  --execute --job-index "$SLURM_ARRAY_TASK_ID" "$@"
