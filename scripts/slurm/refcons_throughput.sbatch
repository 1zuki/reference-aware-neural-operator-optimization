#!/usr/bin/env bash
#SBATCH --job-name=refcons_speed
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig1-18
#SBATCH --gres=gpu:1g.18gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=refcons-speed-%j.log
set -euo pipefail
: "${SLURM_JOB_ID:?Run this script with sbatch}"
: "${REFCONS_REPO:?Set REFCONS_REPO to the refcons checkout}"
if (( $# == 0 )); then
  echo 'Pass the exact approved refcons command as script arguments.' >&2
  exit 2
fi
cd -- "$REFCONS_REPO"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
nvidia-smi -L
# Preserves refcons approval, seed, scenario and solver-budget checks.
exec /usr/bin/time -v "$@"
