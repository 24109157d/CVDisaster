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
ENV=/scratch/liuzeyu/anaconda3/envs/cvdisaster_est
RUN=/scratch/liuzeyu/heyinxi/runs/est-backbone-cpu-${SLURM_JOB_ID}
mkdir "$RUN"
mkdir "$RUN/source" "$RUN/cache"
export TMPDIR="$RUN/cache"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export MPLCONFIGDIR="$RUN/cache/matplotlib"
export CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export TF_NUM_INTRAOP_THREADS=8 TF_NUM_INTEROP_THREADS=2
export PATH="$ENV/bin:$PATH"
export LD_LIBRARY_PATH="$ENV/lib"
git -C "$REPO" archive "$1" 'ME CVDisaster/est_experiment_1' | tar -x -C "$RUN/source"
cd "$RUN/source/ME CVDisaster/est_experiment_1"
printf 'EST_BACKBONE_CPU job=%s commit=%s\n' "$SLURM_JOB_ID" "$1"
"$ENV/bin/python" verify_model.py --manifest /scratch/liuzeyu/heyinxi/runs/est-experiment-1-4663308/manifest --output "$RUN/verification"
"$ENV/bin/python" probe.py --manifest /scratch/liuzeyu/heyinxi/runs/est-experiment-1-4663308/manifest --output "$RUN/result"
