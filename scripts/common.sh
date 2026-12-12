#!/usr/bin/env bash
# Source from node entry points. Keep the single-suite recorder standalone.
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
REPO=$(dirname "$SCRIPT_DIR")
readonly SCRIPT_DIR REPO

die() { printf 'ERROR %s\n' "$*" >&2; exit 1; }
progress() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*"; }
require_fresh() {
    local path
    for path in "$@"; do
        [[ ! -e $path && ! -L $path ]] || die "refusing to replace $path"
    done
}

node_environment() {
    [[ ${CUDA_VISIBLE_DEVICES-0,1,2,3,4,5,6,7} == 0,1,2,3,4,5,6,7 ]] ||
        die 'node stages require all eight GPUs visible in PCI order'
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_MODULE_LOADING=EAGER PYTHONDONTWRITEBYTECODE=1
}

# Resolve paths before changing directory so callers can start outside the repo.
existing_run() {
    if [[ ${1-} == -h || ${1-} == --help ]]; then
        printf 'Usage: %s EXISTING_RUN_DIRECTORY\n' "$0"
        exit 0
    fi
    [[ $# == 1 && -d ${1-} ]] || die "Usage: $0 EXISTING_RUN_DIRECTORY"
    node_environment
    D=$(realpath -- "$1")
    out="$D/isolated"
    bin="$D/build/gpu_calibrator"
    [[ -x $bin ]] || die "missing executable $bin"
    cd "$REPO"
}

new_run() {
    local label=$1
    shift
    if [[ ${1-} == -h || ${1-} == --help ]]; then
        printf 'Usage: %s [NEW_OUTPUT_DIRECTORY]\n' "$0"
        exit 0
    fi
    (( $# <= 1 )) || die "Usage: $0 [NEW_OUTPUT_DIRECTORY]"
    node_environment
    [[ ${JOBS:-18} =~ ^[1-9][0-9]*$ ]] || die 'JOBS must be a positive integer'
    # Makefile expands BUILD_DIR unquoted in recipes.
    if (( $# )); then
        [[ -n $1 && $1 != -* ]] || die 'expected a new output directory'
        D=$(realpath -m -- "$1")
        [[ $D =~ ^/[a-zA-Z0-9._/-]+$ ]] || die "unsupported Makefile build path $D"
        mkdir -- "$1" || die "output must be a new directory $1"
    else
        D=$(mktemp -d "/workspace/calibrator_out/b300_${label}_$(date -u +%Y%m%d_%H%M%S)_XXXXXX")
    fi
    out="$D/isolated"
    bin="$D/build/gpu_calibrator"
    cd "$REPO"
    progress "Results in $D"
    mkdir "$D"/{build,logs,analysis,env,extras}
    trap 'printf "Failure near %s line %s. Check %s/logs\n" "$0" "$LINENO" "$D" >&2' ERR
    nvcc --version > "$D/env/toolchain.txt"
    nvidia-smi -q > "$D/env/before.txt"
    nvidia-smi topo -m > "$D/env/topo.txt"
    nvidia-smi --query-gpu=index,pci.bus_id,name,uuid --format=csv,noheader > "$D/env/devices.csv"
    [[ $(grep -c B300 "$D/env/devices.csv") == 8 ]] || die 'expected eight B300 cards'
    printf 'GPU_ARCH=sm_103a\nJOBS=%s\nCUDA_DEVICE_ORDER=%s\nCUDA_MODULE_LOADING=%s\n' \
        "${JOBS:-18}" "$CUDA_DEVICE_ORDER" "$CUDA_MODULE_LOADING" > "$D/env/build.env"
}

build_calibrator() {
    make -j"${JOBS:-18}" GPU_ARCH=sm_103a BUILD_DIR="$D/build" all
}

audit_calibrator() {
    local analysis="$D/analysis"
    cuobjdump --list-elf "$bin" > "$analysis/elf.txt"
    grep -q 'sm_103a' "$analysis/elf.txt" || die "sm_103a missing in $analysis/elf.txt"
    cuobjdump --dump-sass "$bin" > "$analysis/full.sass"
    python3 scripts/verify_isa.py --dump-file "$analysis/full.sass" --arch sm_103a > "$D/logs/verify_isa.log" 2>&1
    python3 scripts/audit_backedges.py "$analysis/full.sass" "$analysis/backedges.json" > "$analysis/loop_checks.log" 2>&1
}

stop_monitor() {
    local rc=0
    [[ -n ${monitor:-} ]] || return 0
    touch "$D/env/telemetry.stop" || rc=1
    wait "$monitor" || rc=$?
    monitor=
    return "$rc"
}

start_monitor() {
    local i
    python3 scripts/monitor_b300.py "$D/env/telemetry.csv" 0.05 > "$D/logs/monitor.log" 2>&1 &
    monitor=$!
    trap 'rc=$?; stop_monitor || rc=1; exit "$rc"' EXIT
    # The monitor flushes its header and first batch together.
    for ((i=0; i<200; ++i)); do
        kill -0 "$monitor" 2>/dev/null || break
        [[ ! -s $D/env/telemetry.csv ]] || return 0
        sleep 0.1
    done
    die "monitor did not start, see $D/logs/monitor.log"
}

complete_node() {
    kill -0 "$monitor" || die 'telemetry monitor exited early'
    stop_monitor
    trap - EXIT
    awk -F, 'NR>1 {seen[$2]++} END {for(i=0;i<8;i++) if(!seen[i]) exit 1}' "$D/env/telemetry.csv"
    nvidia-smi -q > "$D/env/after.txt"
    date -u +%FT%TZ > "$D/COMPLETE"
}

# Preserve the recorded CPU affinities, including the original GPU 7 full run.
run_pinned() {
    local gpu=$1 folder=$2 suite=$3
    local cpu=${4:-$((8 + gpu % 4 + 64 * (gpu / 4)))}
    taskset -c "$cpu" bash "$SCRIPT_DIR/run_recorded.sh" "$bin" "$folder" "$gpu" "$suite"
}

fit_profile() {
    require_fresh "$2"
    python3 -B "$REPO/fitters/b300_profile_fitter.py" --input "$1" --output "$2"
    [[ -s $2 ]] || die "empty model $2"
}

run_full() {
    local gpu=$1 folder="$out/full"
    local model="$folder/gpu${gpu}_model.json"
    require_fresh "$model"
    progress "GPU $gpu full suite"
    run_pinned "$gpu" "$folder" all "${2:-}"
    fit_profile "$folder/gpu${gpu}_all.json" "$model"
}

# Reap every PID even if an earlier GPU failed. Never use bare wait here.
run_eight() {
    local stage=$1 worker=$2 gpu rc=0
    local -a pids=()
    progress "Starting $stage"
    for gpu in {0..7}; do
        "$worker" "$gpu" "$stage" &
        pids[gpu]=$!
    done
    for gpu in {0..7}; do
        if wait "${pids[gpu]}"; then
            continue
        else
            rc=$?
            printf 'ERROR %s on GPU %s exited %s\n' "$stage" "$gpu" "$rc" >&2
        fi
    done
    (( rc == 0 )) || return "$rc"
    progress "Finished $stage"
}
