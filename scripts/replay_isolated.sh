#!/usr/bin/env bash
# Usage: bash scripts/replay_isolated.sh [NEW_OUTPUT_DIR]
# Run on an idle 8x B300 node with the original CPU affinity (8-11,72-75),
# CUDA 13, nvidia-nccl, pynvml and CUDA PyTorch. Does not change GPU settings
# or stop services. Dedicated addenda (FP64, INT4, I-cache, steady, etc.) are separate.
set -Eeuo pipefail
set -o noclobber
source "$(dirname -- "${BASH_SOURCE[0]}")/common.sh"
roof=${ROOFLINE_SOURCE:-"$REPO/extras/b300_roofline.cu"}
if [[ -z ${ROOFLINE_SOURCE:-} && ! -f $roof ]]; then
    roof="$REPO/../extras/b300_roofline.cu"
fi
if [[ -z ${ROOFLINE_SOURCE:-} && ! -f $roof ]]; then
    roof=/workspace/b300_bench/b300_roofline.cu
fi
[[ -f $roof && -r $roof ]] || die 'set ROOFLINE_SOURCE to a readable b300_roofline.cu'
roof=$(realpath -- "$roof")
new_run replay "$@"
python3 -B -c 'import nvidia.nccl, pynvml, torch; print(torch.__version__, torch.version.cuda)' > "$D/env/python.txt"

build() {
    build_calibrator
    local name
    local -a flags=(-arch=sm_103a -O3 -std=c++17 -lineinfo)
    for name in peer_matrix peer_concurrent hbm ipc smid_pages smid_remap; do
        nvcc "${flags[@]}" "extras/$name.cu" -lcuda -o "$D/build/$name"
    done
    bash extras/build_nccl.sh "$D/build/collectives"
    nvcc "${flags[@]}" -Iinclude --expt-relaxed-constexpr extras/ultra_fp4.cu -o "$D/extras/ultra_fp4_sweep"
    cp -- "$roof" "$D/extras/b300_roofline.cu"
    nvcc "${flags[@]}" "$D/extras/b300_roofline.cu" -lcublasLt -lcublas -o "$D/build/b300_roofline"
}
printf 'Building sm_103a binaries\n'
build > "$D/logs/build.log" 2>&1
sha256sum "$D"/build/{gpu_calibrator,b300_roofline,collectives,hbm,peer_matrix,peer_concurrent,ipc,smid_pages,smid_remap} \
    "$D"/extras/{ultra_fp4_sweep,b300_roofline.cu} > "$D/env/build.sha256"
audit_calibrator
python3 extras/check_compute_sass.py "$D/analysis/full.sass" > "$D/analysis/compute_loops.json" 2> "$D/logs/compute_loops.log"
for name in hbm smid_pages smid_remap; do
    cuobjdump --dump-sass "$D/build/$name" > "$D/analysis/$name.sass"
done
cuobjdump --dump-sass "$D/extras/ultra_fp4_sweep" > "$D/extras/ultra_fp4_sweep.sass"

start_monitor
for stage in eight_card finish_node remaining_full; do
    progress "Starting $stage"
    bash "scripts/$stage.sh" "$D" 2>&1 | tee "$D/logs/$stage.log"
    kill -0 "$monitor" || die 'telemetry monitor exited early'
done

# Confirm all 40 recorded runs and eight fitted models before additional probes.
python3 - "$out" <<'PY' | tee "$D/logs/validate.log"
import json, pathlib, sys
out = pathlib.Path(sys.argv[1])
def check(ok, path):
    if not ok:
        raise SystemExit(f"Incomplete or invalid evidence: {path}")
for g in range(8):
    for suite in ("compute", "memory", "consistency", "movement", "all"):
        folder = {"movement": "movement_parallel", "all": "full"}.get(suite, suite)
        base = out / folder / f"gpu{g}_{suite}"
        check(base.with_suffix(".exit").read_text().strip() == "0", base)
        check("[DONE]" in base.with_suffix(".log").read_text(), base)
        with base.with_suffix(".samples.csv").open() as f:
            check(f.readline().startswith("file,line,") and f.readline().strip(), base)
        raw = json.loads(base.with_suffix(".json").read_text())
        meta = raw["device_meta"]
        check(meta["device_id"] == g and meta["compute_capability"] == "10.3a"
              and raw["per_probe_telemetry"], base)
    for key in ("compute_subsystem", "memory_subsystem", "movement_subsystem",
                "interconnect_and_rdma", "consistency_and_atomics"):
        check(raw.get(key), base)
    path = out / "full" / f"gpu{g}_model.json"
    model = json.loads(path.read_text())
    check(model["quota"]["arch_code"] == "10.3a" and model["quota"]["cu_count"] == meta["sm_count"]
          and model["fitted_records"], path)
    print(f"GPU {g} recorded suites and fitted model present")
PY
rows() {
    local file=$1 expected=$2
    [[ $(wc -l < "$file") == $((expected+1)) ]] || die "expected $expected data rows in $file"
}
for g in {0..7}; do
    rows "$out/hbm_gpu$g.csv" 90
    rows "$out/fp4_gpu$g.csv" 756
    rows "$out/peer_matrix_issuer$g.csv" 126
    [[ $(grep -c 'errors=0/' "$out/fp4_gpu$g.log") == 12 ]] || die "GPU $g FP4 validation"
    [[ $(grep -c 'TFLOPS' "$out/lt_gpu$g.log") == 42 ]] || die "GPU $g cuBLASLt sweep"
done
for n in 2 4 8; do rows "$out/nccl$n.csv" 162; done
rows "$out/peer_concurrent.csv" 30

timeout 100 "$D/build/ipc" > "$out/ipc.csv" 2> "$D/logs/ipc.log"
rows "$out/ipc.csv" 30
mkdir "$out/remap"
smid_group() {
    local name=$1 prefix=$2 count=$3 g pid failed=0
    shift 3
    local -a pids=()
    for g in "$@"; do
        timeout 120 "$D/build/$name" "$g" > "$prefix$g.csv" 2> "$prefix$g.log" &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    (( ! failed )) || die "failed $name worker, see $prefix*.log"
    for g in "$@"; do rows "$prefix$g.csv" "$count"; done
}
smid_group smid_pages "$out/smid_gpu" $((148*256*6)) {0..7}
smid_group smid_remap "$out/remap/gpu" $((148*256*6*2)) 0 7
CUDA_VISIBLE_DEVICES=6 timeout 240 python3 -B extras/torch_dispatch.py > "$out/torch_dispatch.csv" 2> "$D/logs/torch_dispatch.log"
rows "$out/torch_dispatch.csv" 330
complete_node
progress "Replay complete $D"
