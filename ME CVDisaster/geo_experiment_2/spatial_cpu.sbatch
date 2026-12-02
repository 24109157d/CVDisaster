#!/bin/bash
#SBATCH --partition=pub
#SBATCH --account=wanyi
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24000M
#SBATCH --time=02:00:00
#SBATCH --job-name=geo2_spatial_cpu
#SBATCH --output=/scratch/liuzeyu/heyinxi/logs/geo2-spatial-cpu-%j.log
#SBATCH --export=NIL
set -euo pipefail
export PATH=/usr/bin:/bin
SOURCE=$(realpath "$1")
RUN=/scratch/liuzeyu/heyinxi/runs/geo2-spatial-cpu-${SLURM_JOB_ID}
mkdir "$RUN" "$RUN/cache"
export TMPDIR="$RUN/cache" XDG_CACHE_HOME="$RUN/cache"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
GEO_ENV=/scratch/liuzeyu/anaconda3/envs/cvdisaster_geoloc
export LD_LIBRARY_PATH="$GEO_ENV/lib" PATH="$GEO_ENV/bin:$PATH"
cd "$SOURCE"
python 'ME CVDisaster/geo_experiment_2/spatial_probe.py' --repository "$SOURCE" \
    --checkpoint /scratch/liuzeyu/heyinxi/runs/geo_partial_match_fixed40-train-4316915/output/best_fusion.pth \
    --output "$RUN/spatial_probe.json"
