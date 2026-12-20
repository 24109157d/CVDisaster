#!/bin/bash
set -euo pipefail
if [ "$#" -ne 3 ]; then
    printf '%s\n' '需要依次提供源码目录、位置元数据路径、提交号' >&2
    exit 2
fi
SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" && pwd)
# 提交入口统一规定：每组两张 GPU，六组最多同时运行一组。
# 命令行参数优先于 SBATCH 环境变量及脚本中的资源声明。
exec sbatch --array=0-5%1 --gres=gpu:2 "$SCRIPT_DIR/train_gpu.sbatch" "$1" "$2" "$3"
