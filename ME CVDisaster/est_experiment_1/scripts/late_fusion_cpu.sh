#!/bin/bash
set -euo pipefail
export PATH=/usr/bin:/bin
if (( $# != 1 )) || [[ -z "${SLURM_JOB_ID:-}" ]] || [[ -z "${SLURMD_NODENAME:-}" ]]; then
    printf '需要计算节点与独立源码目录\n' >&2
    exit 2
fi
EST=/scratch/liuzeyu/heyinxi/CVDisaster/ME\ CVDisaster/est_experiment_1
SOURCE=$(realpath "$1")
case "$SOURCE" in
    "$EST"/.local-cache/information-source-*) ;;
    *) printf '源码目录超出实验范围\n' >&2; exit 2 ;;
esac
RUN="$EST/.local-cache/information-${SLURM_JOB_ID}"
export TMPDIR="$RUN/cache" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
EST_ENV=/scratch/liuzeyu/anaconda3/envs/cvdisaster_est
export LD_LIBRARY_PATH="$EST_ENV/lib"
"$EST_ENV/bin/python" "$SOURCE/late_fusion_probe.py" \
    --manifest /scratch/liuzeyu/heyinxi/runs/est-experiment-1-4663308/manifest \
    --features /scratch/liuzeyu/heyinxi/runs/est-probe-cpu-4675460/result \
    --output "$RUN/late-fusion" > "$RUN/late-fusion.log" 2>&1
