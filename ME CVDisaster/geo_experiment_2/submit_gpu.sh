#!/bin/bash
set -euo pipefail
if [[ $# -ne 2 ]]; then
    printf '%s\n' '请提供源码快照目录和完整 Git 提交号' >&2
    exit 2
fi
source_dir=$(realpath "$1")
dir="$source_dir/ME CVDisaster/geo_experiment_2"
[[ "$(cat "$dir/SOURCE_COMMIT")" == "$2" ]]
unset SBATCH_ARRAY_INX
check=$(sbatch --parsable "$dir/preflight_cpu.sbatch" "$source_dir")
printf 'CPU %s\n' "$check"
exec sbatch --dependency="afterok:${check%%;*}" --gres=gpu:2 "$dir/train_gpu.sbatch" "$source_dir" "$2"
