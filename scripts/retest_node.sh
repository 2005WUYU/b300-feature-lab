#!/usr/bin/env bash
# Shorter historical pass. Isolated full-node replay is in replay_isolated.sh.
set -Eeuo pipefail
set -o noclobber
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
new_run retest "$@"
mkdir "$D"/{raw,models}

build_tools() {
    build_calibrator
    nvcc -arch=sm_103a -O3 extras/peer_matrix.cu -lcuda -o "$D/build/peer_matrix"
    bash extras/build_nccl.sh "$D/build/collectives"
    local name
    for name in cas128 steady; do
        nvcc -arch=sm_103a -O3 -lineinfo "extras/$name.cu" -lcublas -o "$D/build/$name"
    done
}
build_tools > "$D/logs/build.log" 2>&1
sha256sum "$D"/build/{gpu_calibrator,peer_matrix,collectives,cas128,steady} > "$D/env/build.sha256"
audit_calibrator
start_monitor

iteration=0
for gpu in 0 1 0; do
    ((++iteration))
    folder="$D/raw/run$iteration"
    progress "Full suite $iteration on GPU $gpu"
    bash scripts/run_recorded.sh "$bin" "$folder" "$gpu" all
    fit_profile "$folder/gpu${gpu}_all.json" "$D/models/run$iteration.json"
done
for gpu in {0..7}; do
    progress "Per-card checks on GPU $gpu"
    timeout 60 "$D/build/peer_matrix" "$gpu" -1 64 > "$D/extras/peer_matrix_issuer$gpu.csv" 2> "$D/logs/matrix_$gpu.log"
    for suite in tensor isa; do
        bash scripts/run_recorded.sh "$bin" "$D/raw/per_card" "$gpu" "$suite"
    done
done
for ranks in 2 4 8; do
    timeout 120 "$D/build/collectives" "$ranks" > "$D/extras/nccl$ranks.csv" 2> "$D/logs/nccl$ranks.log"
done
"$D/build/cas128" 4 > "$D/extras/cas128.csv" 2> "$D/logs/cas128.log"
"$D/build/steady" 5 30 > "$D/extras/steady_gpu5.csv" 2> "$D/logs/steady_gpu5.log"
complete_node
printf '%s\n' "$D"
