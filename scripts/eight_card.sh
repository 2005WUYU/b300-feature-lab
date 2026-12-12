#!/usr/bin/env bash
# First isolated stage. The parent run must already contain the built probes.
set -euo pipefail
set -o noclobber
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
existing_run "$@"
for binary in "$D"/build/{hbm,b300_roofline,collectives,peer_matrix} "$D/extras/ultra_fp4_sweep"; do
    [[ -x $binary ]] || die "missing executable $binary"
done
mkdir "$out"
nvidia-smi --query-gpu=index,pci.bus_id,memory.free,memory.used,utilization.gpu --format=csv > "$out/initial.csv"
nvidia-smi -q > "$out/before.txt"

worker() {
    local gpu=$1 mode=$2
    local prefix="$out/${mode}_gpu$gpu"
    case "$mode" in
        hbm) timeout 60 "$D/build/hbm" "$gpu" > "$prefix.csv" 2> "$prefix.log" ;;
        fp4) CUDA_VISIBLE_DEVICES=$gpu timeout 90 "$D/extras/ultra_fp4_sweep" 21 > "$prefix.csv" 2> "$prefix.log" ;;
        lt) CUDA_VISIBLE_DEVICES=$gpu timeout 90 "$D/build/b300_roofline" > "$prefix.log" 2>&1 ;;
        *) run_pinned "$gpu" "$out/$mode" "$mode" ;;
    esac
}

for mode in hbm fp4 compute memory consistency lt; do
    run_eight "$mode" worker
done
for ranks in 8 4 2; do
    progress "NCCL $ranks ranks"
    NCCL_DEBUG=WARN NCCL_DEBUG_FILE="$out/nccl${ranks}_debug.log" \
        timeout 100 "$D/build/collectives" "$ranks" > "$out/nccl$ranks.csv" 2> "$out/nccl$ranks.log"
done
for gpu in {0..7}; do
    progress "Peer matrix from GPU $gpu"
    timeout 60 "$D/build/peer_matrix" "$gpu" -1 256 > "$out/peer_matrix_issuer$gpu.csv" 2> "$out/matrix_$gpu.log"
done
run_full 0 8
run_full 7 72
