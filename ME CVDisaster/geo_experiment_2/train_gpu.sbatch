#!/bin/bash
#SBATCH --partition=a100x4
#SBATCH --account=wanyi
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:2
#SBATCH --mem=60000M
#SBATCH --time=1-00:00:00
#SBATCH --array=0-5%1
#SBATCH --job-name=geo2_region
#SBATCH --output=/scratch/liuzeyu/heyinxi/logs/geo2-region-%A_%a.log
#SBATCH --export=NIL
set -euo pipefail
export PATH=/usr/bin:/bin
SOURCE=$(realpath "$1")
METADATA=$(realpath "$2")
export CVDISASTER_COMMIT="$3"
if [ "$(cat "$SOURCE/ME CVDisaster/geo_experiment_2/SOURCE_COMMIT")" != "$CVDISASTER_COMMIT" ]; then
    printf '%s\n' '源码提交记录与提交参数不一致' >&2
    exit 2
fi
VARIANTS=(A B C D E F)
VARIANT=${VARIANTS[$SLURM_ARRAY_TASK_ID]}
RUN=/scratch/liuzeyu/heyinxi/runs/geo2-region-${SLURM_ARRAY_JOB_ID}-${VARIANT}
mkdir "$RUN" "$RUN/cache"
export TMPDIR="$RUN/cache" XDG_CACHE_HOME="$RUN/cache"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
export HF_HUB_OFFLINE=1 HF_HUB_CACHE=/scratch/liuzeyu/heyinxi/pretrained/huggingface/hub
export TORCH_HOME=/scratch/liuzeyu/heyinxi/pretrained/torch
GEO_ENV=/scratch/liuzeyu/anaconda3/envs/cvdisaster_geoloc
export PATH="$GEO_ENV/bin:$PATH" LD_LIBRARY_PATH="$GEO_ENV/lib"
cd "$SOURCE/ME CVDisaster/geo_experiment_2"
python preflight.py --metadata "$METADATA" \
    --features /scratch/liuzeyu/heyinxi/runs/geo2-heading-cpu-4873838/output/features.pth \
    --plan /scratch/liuzeyu/heyinxi/runs/geo2-heading-cpu-4873838/output/plan.json --output "$RUN/preflight"
python train.py --variant "$VARIANT" --metadata "$METADATA" --output "$RUN/output"
