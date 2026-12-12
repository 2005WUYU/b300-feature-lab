#!/usr/bin/env bash
# Output stays separate from the binaries and input cases.
set -euo pipefail
unset PYTHONOPTIMIZE
here=$(cd -- "$(dirname -- "$0")" && pwd)
if (( $# < 4 )); then
    echo 'Usage: run.sh BUILD NEW_OUTPUT {long|scale|unique} GPU [GPU ...]' >&2
    exit 2
fi
build=$(realpath "$1")
dst=$(realpath "$2")
probe=$3
shift 3
case "$probe" in
    long|unique) ;;
    scale) [[ $* == '0 1' ]] || { echo 'Scale reference expects GPUs 0 1' >&2; exit 2; } ;;
    *) echo "Unknown probe $probe" >&2; exit 2 ;;
esac
declare -A seen=()
for gpu in "$@"; do
    [[ $gpu =~ ^[0-7]$ && ! ${seen[$gpu]+x} ]] || { echo "Invalid or repeated GPU $gpu" >&2; exit 2; }
    seen[$gpu]=1
done
(cd "$build" && sha256sum -c SHA256SUMS)
mkdir -- "$dst"
cp "$build"/{cases.txt,SHA256SUMS} "$dst/"
run_gpu() {
    local gpu=$1
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$gpu
    case "$probe" in
        long) timeout 120 "$build/long" 21 "$dst/gpu$gpu.bin" < "$dst/cases.txt" ;;
        scale) timeout 60 "$build/scale" "$dst/gpu$gpu.bin" ;;
        unique) timeout 120 "$build/unique" "$gpu" ;;
    esac
}
declare -a pids=()
for gpu in "$@"; do
    run_gpu "$gpu" > "$dst/gpu$gpu.csv" 2> "$dst/gpu$gpu.log" &
    pids[gpu]=$!
done
rc=0
for gpu in "$@"; do
    wait "${pids[gpu]}" || { rc=$?; echo "GPU $gpu exited $rc" >&2; }
done
if (( rc != 0 )); then exit "$rc"; fi
case "$probe" in
    long) python3 "$here/tcgen05/summarize.py" "$dst" "$@" ;;
    scale) python3 "$here/tcgen05/check_scale.py" "$dst" ;;
    unique) for gpu in "$@";do grep -qx PASS "$dst/gpu$gpu.log";done ;;
esac
date -u +%FT%TZ > "$dst/COMPLETE"
