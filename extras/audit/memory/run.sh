#!/usr/bin/env bash
# Execute one phase at a time on two idle local B300s.
set -euo pipefail
set -o noclobber
if [[ $# != 2 && $# != 3 ]]; then
    echo "Usage: $0 BUILD_DIR NEW_RESULTS [archive.csv]" >&2
    exit 2
fi
src=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
build=$(realpath -- "$1")
(cd "$build"; sha256sum -c manifest.sha256)
[[ -x $build/memory ]] || exit 1
if (( $# == 3 )); then
    [[ -f $3 && -r $3 ]] || { echo "Cannot read $3" >&2; exit 2; }
fi
mkdir -- "$2"
out=$(realpath -- "$2")
if (( $# == 3 )); then cp -- "$3" "$out/archive.csv"; fi
cp "$build"/{memory.sass,manifest.sha256} "$out/"
run_phase() {
    local mode=$1 gpu path rc=0
    local -a pids=()
    for gpu in 0 1; do
        case "$mode" in
            span) path="gpu${gpu}_0" ;;
            alias) path="gpu${gpu}_1" ;;
            *) path="$mode$gpu" ;;
        esac
        mkdir "$out/$path"
        (
            cd "$out/$path"
            date -u >run.log
            CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$gpu \
                timeout -k 5 95 "$build/memory" "$gpu" "$mode" >>run.log 2>&1
            date -u >>run.log
        ) &
        pids[gpu]=$!
    done
    for gpu in 0 1; do wait "${pids[gpu]}" || rc=$?; done
    return "$rc"
}
for mode in span alias pairs placement direct; do
    printf '%s %s\n' "$(date -u +%FT%TZ)" "$mode"
    run_phase "$mode"
done
python3 -B "$src/analyze.py" "$out" "$out/analysis" | tee "$out/analysis.log"
