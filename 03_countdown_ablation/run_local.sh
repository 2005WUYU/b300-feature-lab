#!/usr/bin/env bash
# 【本文件在全系统中的位置与建议Review阅读顺序】【建议Review阅读顺序第1/1步】
# 背景：8个进程分别编译CUDA内核并生成缓存。
# 前因：默认的用户目录和临时目录可能位于60GB系统盘。
# 过程：确认仓库和根目录设备不同，检查缓存目标再为本次命令设置路径。
# 后果：子进程继承数据盘目录，父终端的配置不变。
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
python3 - <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, "03_countdown_ablation")
from prepare_assets import LAB, check_storage
for name in ("tmp", "runs", "cache", "cache/hf", "cache/torch", "cache/cuda", "cache/inductor",
             "cache/extensions", "cache/triton", "cache/numba", "cache/cute", "cache/matplotlib"):
    target = LAB / name
    check_storage(target, 0)
    target.mkdir(parents=True, exist_ok=True)
PY
export TMPDIR="$PWD/.lab/tmp" TMP="$PWD/.lab/tmp" TEMP="$PWD/.lab/tmp"
export XDG_CACHE_HOME="$PWD/.lab/cache"
export TRITON_HOME="${TRITON_HOME:-$XDG_CACHE_HOME/triton}"
export HF_HOME="${HF_HOME:-$XDG_CACHE_HOME/hf}" HF_HUB_CACHE="${HF_HUB_CACHE:-$XDG_CACHE_HOME/hf/hub}"
export HF_XET_CACHE="${HF_XET_CACHE:-$XDG_CACHE_HOME/hf/xet}" HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$XDG_CACHE_HOME/hf/datasets}"
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1 HF_HUB_DISABLE_TELEMETRY=1
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$XDG_CACHE_HOME/cuda}" TORCH_HOME="${TORCH_HOME:-$XDG_CACHE_HOME/torch}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-$XDG_CACHE_HOME/inductor}" TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$XDG_CACHE_HOME/extensions}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$XDG_CACHE_HOME/triton}" NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR:-$XDG_CACHE_HOME/numba}"
export CUTE_DSL_CACHE_DIR="${CUTE_DSL_CACHE_DIR:-$XDG_CACHE_HOME/cute}" MPLCONFIGDIR="${MPLCONFIGDIR:-$XDG_CACHE_HOME/matplotlib}"
export B300_KERNEL_DIR="${B300_KERNEL_DIR:-$XDG_CACHE_HOME}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export PYTHONPATH="$PWD:$PWD/01_kernels_cute_ptx:$PWD/02_whitebox_engine:$PWD/03_countdown_ablation${PYTHONPATH:+:$PYTHONPATH}"
exec "$@"
