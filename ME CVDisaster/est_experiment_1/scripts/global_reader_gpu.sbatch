#!/bin/bash
#SBATCH --partition=a100x4
#SBATCH --account=wanyi
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:2
#SBATCH --mem=60000M
#SBATCH --time=5-00:00:00
#SBATCH --job-name=est_global_joint
#SBATCH --output="/scratch/liuzeyu/heyinxi/CVDisaster/ME CVDisaster/est_experiment_1/.local-cache/est-global-joint-%j.log"
#SBATCH --export=NIL

set -euo pipefail
export PATH=/usr/bin:/bin
EST=/scratch/liuzeyu/heyinxi/CVDisaster/ME\ CVDisaster/est_experiment_1
SOURCE=$(realpath "$1")
case "$SOURCE" in
    "$EST"/.local-cache/global-reader-source-*) ;;
    *) exit 2 ;;
esac
RUN="$EST/.local-cache/global-reader-${SLURM_JOB_ID}"
MANIFEST=/scratch/liuzeyu/heyinxi/runs/est-experiment-1-4663308/manifest
EST_ENV=/scratch/liuzeyu/anaconda3/envs/cvdisaster_est
CUDA_COMPILER=/software/nvidia/cuda/11.6
mkdir "$RUN" "$RUN/cache"
export TMPDIR="$RUN/cache" TMP="$RUN/cache" TEMP="$RUN/cache"
export KERAS_HOME="$RUN/cache/keras" XDG_CACHE_HOME="$RUN/cache"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 TF_NUM_INTRAOP_THREADS=8 TF_NUM_INTEROP_THREADS=2
mkdir -p "$RUN/cache/cuda/nvvm/libdevice" "$RUN/cache/cuda/bin"
test -x "$CUDA_COMPILER/bin/ptxas"
test -s "$EST_ENV/lib/libdevice.10.bc"
ln -s "$EST_ENV/lib/libdevice.10.bc" "$RUN/cache/cuda/nvvm/libdevice/libdevice.10.bc"
ln -s "$CUDA_COMPILER/bin/ptxas" "$RUN/cache/cuda/bin/ptxas"
export XLA_FLAGS="--xla_gpu_cuda_data_dir=$RUN/cache/cuda"
export LD_LIBRARY_PATH="$EST_ENV/lib" PATH="$EST_ENV/bin:$RUN/cache/cuda/bin:$PATH"
export PYTHONPATH="$EST/.local-cache/information-4702518/cache/dependencies"
cd "$SOURCE"
sha256sum --check SHA256SUMS
cp "$0" "$RUN/submitted.sbatch"
nvidia-smi
python -c "import tensorflow as tf, pyproj; print('ENVIRONMENT', tf.__version__, pyproj.__version__, flush=True)"
for READER in global joint; do
    printf 'EST_TRAIN_START reader=%s job=%s\n' "$READER" "$SLURM_JOB_ID"
    python train.py --manifest "$MANIFEST" --output "$RUN/$READER" --fusion-reader "$READER" --gpus 2
    python evaluate.py --manifest "$MANIFEST" --run "$RUN/$READER" --output "$RUN/$READER/evaluation" --gpus 2
done
python compare_runs.py --reference "$RUN/joint/evaluation" --candidate "$RUN/global/evaluation" --output "$RUN/comparison"
printf 'EST_COMPARISON_COMPLETE job=%s directory=%s\n' "$SLURM_JOB_ID" "$RUN"
