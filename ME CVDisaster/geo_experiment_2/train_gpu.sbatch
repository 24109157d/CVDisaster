#!/bin/bash
#SBATCH --partition=a100x4
#SBATCH --account=wanyi
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:2
#SBATCH --mem=60000M
#SBATCH --time=1-00:00:00
#SBATCH --job-name=geo2_review
#SBATCH --output=/scratch/liuzeyu/heyinxi/logs/geo2-review-%j.log
#SBATCH --export=NIL
set -euo pipefail
export PATH=/usr/bin:/bin
SOURCE=$(realpath "$1")
export CVDISASTER_COMMIT="$2"
if [ "$(cat "$SOURCE/ME CVDisaster/geo_experiment_2/SOURCE_COMMIT")" != "$CVDISASTER_COMMIT" ]; then
    printf '%s\n' '源码提交记录与提交参数不一致' >&2
    exit 2
fi
RUN=/scratch/liuzeyu/heyinxi/runs/geo2-review-${SLURM_JOB_ID}
mkdir "$RUN" "$RUN/cache"
export TMPDIR="$RUN/cache" XDG_CACHE_HOME="$RUN/cache"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export HF_HUB_OFFLINE=1 HF_HUB_CACHE=/scratch/liuzeyu/heyinxi/pretrained/huggingface/hub
export TORCH_HOME=/scratch/liuzeyu/heyinxi/pretrained/torch
GEO_ENV=/scratch/liuzeyu/anaconda3/envs/cvdisaster_geoloc
export PATH="$GEO_ENV/bin:$PATH" LD_LIBRARY_PATH="$GEO_ENV/lib"
cd "$SOURCE/ME CVDisaster/geo_experiment_2"
python train.py --internal --output "$RUN/internal"
python check_internal.py "$RUN/internal/result.json"
if [[ -f "$RUN/internal/approved" ]]; then
    python train.py --output "$RUN/output"
fi
