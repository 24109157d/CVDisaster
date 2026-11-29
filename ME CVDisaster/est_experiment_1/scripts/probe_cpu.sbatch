#!/bin/bash
#SBATCH --partition=pub
#SBATCH --account=wanyi
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24000M
#SBATCH --time=04:00:00
#SBATCH --job-name=est_backbone_cpu
#SBATCH --output=/scratch/liuzeyu/heyinxi/logs/est-backbone-cpu-%j.log
#SBATCH --export=NIL

set -euo pipefail
export PATH=/usr/bin:/bin
if (( $# != 1 )) || [[ ! "$1" =~ ^[0-9a-f]{40}$ ]]; then
    printf '必须提供完整 Git 提交号\n' >&2
    exit 2
fi
REPO=/scratch/liuzeyu/heyinxi/CVDisaster
EST_ENV=/scratch/liuzeyu/anaconda3/envs/cvdisaster_est
RUN=/scratch/liuzeyu/heyinxi/runs/est-backbone-cpu-${SLURM_JOB_ID}
mkdir "$RUN"
mkdir "$RUN/source" "$RUN/cache"
export TMPDIR="$RUN/cache"
export KERAS_HOME="$RUN/cache/keras" XDG_CACHE_HOME="$RUN/cache"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$RUN/cache/matplotlib"
export CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export TF_NUM_INTRAOP_THREADS=8 TF_NUM_INTEROP_THREADS=2
export PATH="$EST_ENV/bin:$PATH"
export LD_LIBRARY_PATH="$EST_ENV/lib"
export PYTHONPATH="$RUN/cache/dependencies"
ASSETS="$REPO/ME CVDisaster/est_experiment_1/.local-cache/wheels"
sha256sum --check "$ASSETS/SHA256SUMS"
printf 'e9b54de76e530bb6cf0ccd036787103acb58fd42ba930ea8bf948ddbaa2f61d1  %s\n' "$ASSETS/certifi-2026.10.23-py3-none-any.whl" | sha256sum --check
"$EST_ENV/bin/python" -m pip install --no-index --find-links "$ASSETS" --target "$RUN/cache/dependencies" pyproj==3.6.1 certifi==2026.10.23
"$EST_ENV/bin/python" -m pip check
git -C "$REPO" archive "$1" 'ME CVDisaster/est_experiment_1' | tar -x -C "$RUN/source"
cd "$RUN/source/ME CVDisaster/est_experiment_1"
printf 'EST_BACKBONE_CPU job=%s commit=%s\n' "$SLURM_JOB_ID" "$1"
"$EST_ENV/bin/python" probe.py --manifest /scratch/liuzeyu/heyinxi/runs/est-experiment-1-4663308/manifest --output "$RUN/result"
