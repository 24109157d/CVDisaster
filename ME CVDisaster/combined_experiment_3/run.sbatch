#!/bin/bash
#SBATCH --account=wanyi
#SBATCH --partition=a100x4
#SBATCH --gres=gpu:2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=60000M
#SBATCH --time=7-00:00:00
#SBATCH --job-name=joint3
#SBATCH --output=/scratch/liuzeyu/heyinxi/logs/%x-%j.log
#SBATCH --export=NIL
set -euo pipefail
ROOT=/scratch/liuzeyu/heyinxi
DATA="$ROOT/dataset/m1749324/CVIAN"
RUN="$ROOT/runs/joint3-$SLURM_JOB_ID"
ENV=/scratch/liuzeyu/anaconda3/envs/cvdisaster_geoloc
export PATH="$ENV/bin:/usr/bin:/bin" LD_LIBRARY_PATH="$ENV/lib"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
export CVDISASTER_COMMIT="$2"
export TMPDIR="$RUN/cache" XDG_CACHE_HOME="$RUN/cache"
mkdir "$RUN" "$TMPDIR"
cd "$1/ME CVDisaster/combined_experiment_3"
shift 2
df -h /dev/shm "$RUN"
nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv
python run.py --data "$DATA" --cvusa "$ROOT/pretrained/weights_e40_98.6830.pth" \
    --weights "$ROOT/pretrained/convnext_tiny-983f1562.pth" --output "$RUN/output" "$@"
if [[ "$*" == *"--mode final"* ]]; then
    python benchmark.py "$DATA/val_60.csv" "$RUN/output/retrieved.csv"
fi
