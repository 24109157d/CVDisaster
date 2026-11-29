#!/bin/bash
#SBATCH --partition=pub
#SBATCH --account=wanyi
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24000M
#SBATCH --time=04:00:00
#SBATCH --job-name=est_probe_cpu
#SBATCH --output=/scratch/liuzeyu/heyinxi/logs/est-probe-cpu-%j.log
#SBATCH --export=NIL

set -euo pipefail
export PATH=/usr/bin:/bin
if (( $# != 1 )) || [[ ! "$1" =~ ^[0-9a-f]{40}$ ]]; then
    printf '必须提供一个完整 Git 提交号\n' >&2
    exit 2
fi
REPO=/scratch/liuzeyu/heyinxi/CVDisaster
ENV=/scratch/liuzeyu/anaconda3/envs/cvdisaster_est
COMMIT=$1
CURRENT=$(git -C "$REPO" rev-parse HEAD)
if [[ "$CURRENT" != "$COMMIT" ]]; then
    printf '超算当前提交号与请求提交号不一致\n' >&2
    exit 2
fi
RUN=/scratch/liuzeyu/heyinxi/runs/est-probe-cpu-${SLURM_JOB_ID}
mkdir "$RUN"
mkdir "$RUN/source"
mkdir "$RUN/cache"
export TMPDIR="$RUN/cache"
export KERAS_HOME="$RUN/cache/keras"
export XDG_CACHE_HOME="$RUN/cache"
export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export TF_NUM_INTRAOP_THREADS=8
export TF_NUM_INTEROP_THREADS=2
export PATH="$ENV/bin:$PATH"
export LD_LIBRARY_PATH="$ENV/lib"
git -C "$REPO" archive "$COMMIT" 'ME CVDisaster/est_experiment_1' | tar -x -C "$RUN/source"
cd "$RUN/source/ME CVDisaster/est_experiment_1"
printf 'EST_CPU_PROBE_START job_id=%s commit=%s seed=626\n' "$SLURM_JOB_ID" "$COMMIT"
"$ENV/bin/python" frozen_feature_probe.py \
    --manifest /scratch/liuzeyu/heyinxi/runs/est-experiment-1-4663308/manifest \
    --output "$RUN/result" --batch-size 8
