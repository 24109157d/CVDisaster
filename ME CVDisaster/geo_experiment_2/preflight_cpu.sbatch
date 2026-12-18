#!/bin/bash
#SBATCH --partition=pub
#SBATCH --account=wanyi
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32000M
#SBATCH --time=02:00:00
#SBATCH --job-name=geo2_preflight
#SBATCH --output=/scratch/liuzeyu/heyinxi/logs/geo2-preflight-%j.log
#SBATCH --export=NIL
set -euo pipefail
export PATH=/usr/bin:/bin
SOURCE=$(realpath "$1")
METADATA=$(realpath "$2")
RUN=/scratch/liuzeyu/heyinxi/runs/geo2-preflight-${SLURM_JOB_ID}
mkdir "$RUN" "$RUN/cache"
export TMPDIR="$RUN/cache" XDG_CACHE_HOME="$RUN/cache"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
GEO_ENV=/scratch/liuzeyu/anaconda3/envs/cvdisaster_geoloc
export PATH="$GEO_ENV/bin:$PATH" LD_LIBRARY_PATH="$GEO_ENV/lib"
cd "$SOURCE/ME CVDisaster/geo_experiment_2"
python preflight.py --metadata "$METADATA" \
    --features /scratch/liuzeyu/heyinxi/runs/geo2-heading-cpu-4873838/output/features.pth \
    --plan /scratch/liuzeyu/heyinxi/runs/geo2-heading-cpu-4873838/output/plan.json --output "$RUN/output"
