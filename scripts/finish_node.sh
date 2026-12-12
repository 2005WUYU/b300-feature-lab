#!/usr/bin/env bash
# Run after eight_card.sh. Parallel movement includes host-path contention.
set -euo pipefail
set -o noclobber
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
existing_run "$@"
[[ -d $out && -x $D/build/peer_concurrent ]] || die "missing isolated run or peer_concurrent in $D"
require_fresh "$out"/{peer_concurrent.csv,peer_concurrent.log,movement_parallel,after.csv}
mkdir "$out/movement_parallel"
timeout 100 "$D/build/peer_concurrent" > "$out/peer_concurrent.csv" 2> "$out/peer_concurrent.log"

movement_worker() {
    run_pinned "$1" "$out/movement_parallel" movement
}
run_eight movement movement_worker
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv > "$out/after.csv"
