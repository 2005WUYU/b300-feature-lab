#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/nccl_common.sh"

if [[ $# == 2 && $2 == build ]]; then
    build_probe library "$1"
    exit
fi
if (( $# < 6 || $# > 8 )); then
    echo 'Usage: nccl.sh DIR build | DIR RUN DEVICES ALGO RANKS MAX_MiB [FORMAT] [FIRST_RANK]' >&2
    exit 2
fi
dst=$(realpath "$1")
[[ $2 =~ ^[a-zA-Z0-9_-]+$ && $5 =~ ^[2-8]$ && $6 =~ ^[1-9][0-9]?$ && $6 -le 64 && ${8:-0} =~ ^[0-6]$ ]] ||
    { echo 'Expected a run name, 2–8 ranks, 1–64 MiB and a valid first rank.' >&2; exit 2; }
dir=$dst/$2
export CUDA_VISIBLE_DEVICES=$3
configure_run "$dir" "$4"
timeout 150 "$dst/library" "$5" "$dir" "$6" "${7:-all}" "${8:-0}" > "$dir/run.log" 2>&1
