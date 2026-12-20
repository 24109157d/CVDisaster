#!/bin/bash
#SBATCH --account=wanyi
#SBATCH --partition=a100x4
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=60000M
#SBATCH --time=7-00:00:00
#SBATCH --job-name=joint2
#SBATCH --output=/scratch/liuzeyu/heyinxi/logs/%x-%j.log
#SBATCH --export=NIL
set -euo pipefail
export PATH=/usr/bin:/bin
ROOT=/scratch/liuzeyu/heyinxi
RUN="$ROOT/runs/joint2-$SLURM_JOB_ID"
mkdir "$RUN" "$RUN/cache"
export TMPDIR="$RUN/cache" XDG_CACHE_HOME="$RUN/cache" CVDISASTER_COMMIT="$2"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export HF_HUB_OFFLINE=1 HF_HUB_CACHE="$ROOT/pretrained/huggingface/hub" TORCH_HOME="$ROOT/pretrained/torch"
ENV=/scratch/liuzeyu/anaconda3/envs/cvdisaster_geoloc
export PATH="$ENV/bin:$PATH" LD_LIBRARY_PATH="$ENV/lib"
cd "$1/ME CVDisaster/combined_experiment_2"
if [[ "$3" == check ]]; then
    cp "$ROOT/runs/geo3-$4/checked.pth" "$RUN/"
else
    python retrieve.py "$ROOT/runs/geo3-$4/output/best_fusion.pth" "$RUN"
fi
python joint.py "$RUN" "$3"
