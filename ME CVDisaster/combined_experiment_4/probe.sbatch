#!/bin/bash
#SBATCH --account=wanyi
#SBATCH --partition=hpib
#SBATCH --array=0-3
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=15000M
#SBATCH --time=02:00:00
#SBATCH --job-name=j4cpu
#SBATCH --output=/scratch/liuzeyu/heyinxi/logs/j4cpu-%A-%a.log
#SBATCH --export=NIL
set -euo pipefail
ROOT=/scratch/liuzeyu/heyinxi
ENV=/scratch/liuzeyu/anaconda3/envs/cvdisaster_geoloc
export PATH="$ENV/bin:/usr/bin:/bin" LD_LIBRARY_PATH="$ENV/lib"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
export TMPDIR="$PWD/cache-$SLURM_JOB_ID" XDG_CACHE_HOME="$PWD/cache-$SLURM_JOB_ID"
mkdir "$TMPDIR"
python extract.py --data "$ROOT/dataset/m1749324/CVIAN" --base "$1" --weights "$ROOT/pretrained" \
    --shard "$SLURM_ARRAY_TASK_ID" --output "$SLURM_ARRAY_JOB_ID-$SLURM_ARRAY_TASK_ID.npz" "${@:2}"
