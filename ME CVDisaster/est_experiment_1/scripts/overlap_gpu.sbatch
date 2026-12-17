#!/bin/bash
#SBATCH --partition=a100x4
#SBATCH --account=wanyi
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:2
#SBATCH --mem=60000M
#SBATCH --time=5-00:00:00
#SBATCH --job-name=est_overlap4
#SBATCH --output="/scratch/liuzeyu/heyinxi/CVDisaster/ME CVDisaster/est_experiment_1/.local-cache/est-overlap4-%j.log"
#SBATCH --export=NIL

set -euo pipefail
export PATH=/usr/bin:/bin
EST=/scratch/liuzeyu/heyinxi/CVDisaster/ME\ CVDisaster/est_experiment_1
SOURCE=$(realpath "$1")
case "$SOURCE" in
    "$EST"/.local-cache/overlap-source-*) ;;
    *) exit 2 ;;
esac
RUN="$EST/.local-cache/overlap-${SLURM_JOB_ID}"
MANIFEST=/scratch/liuzeyu/heyinxi/runs/est-experiment-1-4663308/manifest
EST_ENV=/scratch/liuzeyu/anaconda3/envs/cvdisaster_est
CUDA_COMPILER=/software/nvidia/cuda/11.6
mkdir "$RUN" "$RUN/cache"
export TMPDIR="$RUN/cache" TMP="$RUN/cache" TEMP="$RUN/cache"
export KERAS_HOME="$RUN/cache/keras" XDG_CACHE_HOME="$RUN/cache"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TF_NUM_INTRAOP_THREADS=8 TF_NUM_INTEROP_THREADS=2
test -x "$CUDA_COMPILER/bin/ptxas"
test -s "$CUDA_COMPILER/nvvm/libdevice/libdevice.10.bc"
export XLA_FLAGS="--xla_gpu_cuda_data_dir=$CUDA_COMPILER"
export LD_LIBRARY_PATH="$EST_ENV/lib" PATH="$EST_ENV/bin:$CUDA_COMPILER/bin:$PATH"
export PYTHONPATH="$EST/.local-cache/information-4702518/cache/dependencies"
cd "$SOURCE"
sha256sum --check SHA256SUMS
cp "$0" "$RUN/submitted.sbatch"
nvidia-smi
python -c "import tensorflow as tf, pyproj; print('ENVIRONMENT', tf.__version__, pyproj.__version__, flush=True)"
python train.py --config patch_config.json --manifest "$MANIFEST" --output "$RUN/training" --gpus 2
python evaluate.py --manifest "$MANIFEST" --run "$RUN/training" --output "$RUN/evaluation" --gpus 2
python compare_runs.py --reference "$EST/.local-cache/global-reader-4775656/global/evaluation" --candidate "$RUN/evaluation" --output "$RUN/comparison"
printf 'EST_OVERLAP_COMPLETE job=%s directory=%s\n' "$SLURM_JOB_ID" "$RUN"
