#!/usr/bin/env bash
set -euo pipefail

if (( $# < 1 || $# > 2 )); then
    echo "Usage: bash run.sh NEW_OUTPUT_DIR [REFERENCE_DIR]" >&2
    exit 2
fi

script_dir=$(cd -- "$(dirname -- "$0")" && pwd -P)
include_dir=$(realpath -- "$script_dir/../../../include")
reference=$(realpath -- "${2:-$script_dir}")

# Prefer the archived snapshot when a verification package contains both names.
# Never combine batches from one naming scheme with curves from another.
if [[ -f $reference/prior_summary_batches.csv && -f $reference/prior_summary_curves.csv ]]; then
    prefix=prior_summary
elif [[ -f $reference/summary_batches.csv && -f $reference/summary_curves.csv ]]; then
    prefix=summary
else
    echo "Missing historical data in $reference" >&2
    echo "Pass a directory with prior_summary_{batches,curves}.csv or summary_{batches,curves}.csv." >&2
    exit 2
fi

mkdir -- "$1"
out=$(realpath -- "$1")
mkdir "$out/wrap"
for table in batches curves; do
    cp -- "$reference/${prefix}_$table.csv" "$out/prior_summary_$table.csv"
done

cd "$script_dir"
for stem in verify wrap; do
    d=$out
    checks=tests
    if [[ $stem == wrap ]]; then
        d=$out/wrap
        checks=wrap
    fi
    nvcc -std=c++17 -O3 -lineinfo -gencode arch=compute_103a,code=sm_103a \
        -I"$include_dir" -Xptxas=-v "$stem.cu" -o "$d/verify" >"$d/build.log" 2>&1
    cuobjdump -sass "$d/verify" >"$d/verify.sass"
    python3 "$checks.py" "$d" prep
    for g in 0 1; do
        CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$g \
            timeout 95 "$d/verify" 21 11 "$d/inputs.bin" "$d/gpu$g.bin" \
            <"$d/cases.txt" >"$d/gpu$g.csv" 2>"$d/gpu$g.log" &
        pid[$g]=$!
    done
    for g in 0 1; do
        wait "${pid[$g]}"
        python3 "$checks.py" "$d" "$g" full
    done
done

python3 summarize.py "$out"
bash confirm.sh "$out"
