#!/usr/bin/env bash
#SBATCH --job-name=opt_speed
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig1-18
#SBATCH --gres=gpu:1g.18gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=opt-speed-%j.log
set -euo pipefail
: "${SLURM_JOB_ID:?Run this script with sbatch}"
: "${OPT_REPO:?Set OPT_REPO to the optimizer checkout}"
cd -- "$OPT_REPO"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
nvidia-smi -L
exec /usr/bin/time -v .venv/bin/python -u scripts/benchmark_optimizer.py "$@"
