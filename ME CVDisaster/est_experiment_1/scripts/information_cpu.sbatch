#!/bin/bash
#SBATCH --partition=pub
#SBATCH --account=wanyi
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24000M
#SBATCH --time=02:00:00
#SBATCH --job-name=est_information_cpu
#SBATCH --output=/scratch/liuzeyu/heyinxi/logs/est-information-cpu-%j.log
#SBATCH --export=NIL

set -euo pipefail
export PATH=/usr/bin:/bin
if (( $# != 1 )); then
    printf '必须提供已核实的独立源码目录\n' >&2
    exit 2
fi
SOURCE=$(realpath "$1")
EST=/scratch/liuzeyu/heyinxi/CVDisaster/ME\ CVDisaster/est_experiment_1
case "$SOURCE" in
    "$EST"/.local-cache/information-source-*) ;;
    *) printf '源码目录超出实验范围\n' >&2; exit 2 ;;
esac
RUN="$EST/.local-cache/information-${SLURM_JOB_ID}"
mkdir "$RUN" "$RUN/cache"
export TMPDIR="$RUN/cache" KERAS_HOME="$RUN/cache/keras" XDG_CACHE_HOME="$RUN/cache"
export MPLCONFIGDIR="$RUN/cache/matplotlib"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export TF_NUM_INTRAOP_THREADS=8 TF_NUM_INTEROP_THREADS=2
EST_ENV=/scratch/liuzeyu/anaconda3/envs/cvdisaster_est
export PATH="$EST_ENV/bin:$PATH" LD_LIBRARY_PATH="$EST_ENV/lib"
export PYTHONPATH="$RUN/cache/dependencies"
ASSETS="$EST/.local-cache/wheels"
sha256sum --check "$ASSETS/SHA256SUMS"
printf 'e9b54de76e530bb6cf0ccd036787103acb58fd42ba930ea8bf948ddbaa2f61d1  %s\n' "$ASSETS/certifi-2026.10.23-py3-none-any.whl" | sha256sum --check
python -m pip install --no-index --find-links "$ASSETS" --target "$RUN/cache/dependencies" pyproj==3.6.1 certifi==2026.10.23
cd "$SOURCE"
sha256sum --check SHA256SUMS
python information_probe.py --manifest /scratch/liuzeyu/heyinxi/runs/est-experiment-1-4663308/manifest \
    --features /scratch/liuzeyu/heyinxi/runs/est-probe-cpu-4675460/result --output "$RUN/result"
