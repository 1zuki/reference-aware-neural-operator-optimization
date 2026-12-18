#!/usr/bin/env bash
#SBATCH --job-name=opt-seed45
#SBATCH --account=uit
#SBATCH --partition=small
#SBATCH --qos=mig1-18
#SBATCH --gres=gpu:1g.18gb:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=72:00:00
#SBATCH --chdir=/datastore/hangdv/tsunami/reference-aware-neural-operator-optimization
#SBATCH --output=/datastore/hangdv/tsunami/reference-aware-neural-operator-optimization/experiments/published_optimizers_256/slurm/%x_%A_%a.out
#SBATCH --error=/datastore/hangdv/tsunami/reference-aware-neural-operator-optimization/experiments/published_optimizers_256/slurm/%x_%A_%a.err
set -euo pipefail

case "${SLURM_ARRAY_TASK_ID:?}" in
  18|19|20|21|22|23|24|25|26|27|28|29) ;;
  *) echo "Unexpected optimizer-array index: $SLURM_ARRAY_TASK_ID" >&2; exit 2 ;;
esac

repo=/datastore/hangdv/tsunami/reference-aware-neural-operator-optimization
python="$repo/.venv/bin/python"
node_root="/tmp/tsunami-${UID}/published_optimizers_256"
cache="$node_root/fast_cache"
config="$node_root/published_optimizers_256.node.yaml"
mkdir -p "$node_root" "$node_root/tmp/$SLURM_JOB_ID"
export TMPDIR="$node_root/tmp/$SLURM_JOB_ID"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 PYTHONUNBUFFERED=1

free_kb=$(df -Pk "$node_root" | awk 'NR==2 {print $4}')
if (( free_kb < 40000000 )); then
  echo "Insufficient node-local scratch for the shared 22GB train/validation cache: ${free_kb}KB free" >&2
  exit 3
fi

# One task builds the immutable manifest-bound cache; peer tasks wait, then reuse it.
exec 9>"$node_root/cache-build.lock"
flock 9
"$python" - "$repo" "$cache" "$config" <<PY
import sys
from pathlib import Path
import yaml
from src.data.pooled_adapter import _ensure_fast_cache
from src.utils.config import load_config

repo, cache, config_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
config = load_config(repo / "configs/experiment/published_optimizers_256.yaml")
train = Path(config["data"]["train_path"])
val = Path(config["data"]["val_path"])
if not train.is_absolute(): train = repo / train
if not val.is_absolute(): val = repo / val
for path, split in ((train, "train"), (val, "val")):
    manifest = yaml.safe_load((path / "shards_manifest.json").read_text())
    if manifest.get("split") != split:
        raise RuntimeError(f"Expected {split} manifest: {path}")
_ensure_fast_cache(train, cache / "train")
_ensure_fast_cache(val, cache / "val")
config["data"]["train_path"] = str(train)
config["data"]["val_path"] = str(val)
config["data"]["fast_cache_dir"] = str(cache)
# Avoid PyTorch worker IPC file-descriptor exhaustion on shared H200 nodes.
config["data"]["num_workers"] = 0
config["data"]["persistent_workers"] = False
tmp = config_path.with_suffix(".tmp")
tmp.write_text(yaml.safe_dump(config, sort_keys=False))
tmp.replace(config_path)
print(f"node_cache={cache}", flush=True)
PY
flock -u 9

printf task=%s host=%s cache=%sn "$SLURM_ARRAY_TASK_ID" "$(hostname)" "$cache"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader
exec "$python" -u scripts/run_optimizer_evaluation.py \
  --execute --job-index "$SLURM_ARRAY_TASK_ID" \
  --config "$config" --device cuda --resume
