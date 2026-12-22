#!/bin/bash
#SBATCH --partition=a100x4
#SBATCH --account=wanyi
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:2
#SBATCH --mem=60000M
#SBATCH --time=2-00:00:00
#SBATCH --job-name=est2_vertical
#SBATCH --output=/scratch/liuzeyu/heyinxi/logs/est2-vertical-%j.log
#SBATCH --export=NIL
set -euo pipefail
export PATH=/usr/bin:/bin
ROOT=/scratch/liuzeyu/heyinxi
SOURCE=$(realpath "$1")
MANIFEST="$ROOT/runs/est-experiment-1-4663308/manifest"
RUN="$ROOT/runs/est2-vertical-$SLURM_JOB_ID"
ENV=/scratch/liuzeyu/anaconda3/envs/cvdisaster_est
CUDA=/software/nvidia/cuda/11.6
test -x "$CUDA/bin/ptxas"
test -s "$ENV/lib/libdevice.10.bc"
test -s "$SOURCE/ME CVDisaster/est_experiment_1/results/4775656/predictions.csv"
mkdir "$RUN" "$RUN/cache"
mkdir -p "$RUN/cache/cuda/nvvm/libdevice" "$RUN/cache/cuda/bin"
ln -s "$ENV/lib/libdevice.10.bc" "$RUN/cache/cuda/nvvm/libdevice/libdevice.10.bc"
ln -s "$CUDA/bin/ptxas" "$RUN/cache/cuda/bin/ptxas"
export TMPDIR="$RUN/cache" TMP="$RUN/cache" TEMP="$RUN/cache"
export KERAS_HOME="$RUN/cache/keras" XDG_CACHE_HOME="$RUN/cache"
export XLA_FLAGS="--xla_gpu_cuda_data_dir=$RUN/cache/cuda"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TF_NUM_INTRAOP_THREADS=8 TF_NUM_INTEROP_THREADS=2
export LD_LIBRARY_PATH="$ENV/lib" PATH="$ENV/bin:$RUN/cache/cuda/bin:$PATH"
export PYTHONPATH="$ROOT/CVDisaster/ME CVDisaster/est_experiment_1/.local-cache/information-4702518/cache/dependencies"
cd "$SOURCE/ME CVDisaster/est_experiment_2"
cp "$0" "$RUN/submitted.sbatch"
nvidia-smi
python run.py train --manifest "$MANIFEST" --run "$RUN/training"
python run.py evaluate --manifest "$MANIFEST" --run "$RUN/training"
