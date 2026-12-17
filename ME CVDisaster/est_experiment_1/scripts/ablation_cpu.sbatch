#!/bin/bash
#SBATCH --partition=pub
#SBATCH --account=wanyi
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24000M
#SBATCH --time=04:00:00
#SBATCH --job-name=est_ablation_cpu
#SBATCH --output=/scratch/liuzeyu/heyinxi/logs/est-ablation-cpu-%j.log
#SBATCH --export=NIL
set -euo pipefail
export PATH=/usr/bin:/bin
EST=/scratch/liuzeyu/heyinxi/CVDisaster/ME\ CVDisaster/est_experiment_1
SOURCE=$(realpath "$1")
case "$SOURCE" in
    "$EST"/.local-cache/ablation-source-*) ;;
    *) exit 2 ;;
esac
RUN="$EST/.local-cache/ablation-${SLURM_JOB_ID}"
mkdir "$RUN" "$RUN/cache"
export TMPDIR="$RUN/cache" KERAS_HOME="$RUN/cache/keras" XDG_CACHE_HOME="$RUN/cache"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TF_NUM_INTRAOP_THREADS=8 TF_NUM_INTEROP_THREADS=2
EST_ENV=/scratch/liuzeyu/anaconda3/envs/cvdisaster_est
export LD_LIBRARY_PATH="$EST_ENV/lib" PATH="$EST_ENV/bin:$PATH"
export PYTHONPATH="$EST/.local-cache/information-4702518/cache/dependencies"
cd "$SOURCE"
sha256sum --check SHA256SUMS
python ablation_cpu.py --manifest /scratch/liuzeyu/heyinxi/runs/est-experiment-1-4663308/manifest --output "$RUN/result"
