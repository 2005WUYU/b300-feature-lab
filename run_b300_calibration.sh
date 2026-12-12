#!/usr/bin/env bash
# Build the native calibrator, audit all kernel instances, then collect and fit.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONDONTWRITEBYTECODE=1

usage() {
    cat <<'HELP'
Usage: bash run_b300_calibration.sh [--verify-only] [--quick] [--suite NAME] [--device GPU] [--output FILE]
  --verify-only    Compile and audit the binary without launching probes
  --quick          Use the calibrator's shorter measurement schedule
  --output FILE    Choose the raw JSON file. The model is written beside it
  GPU_ARCH, BUILD_DIR, JOBS and PROFILE_DIR override the defaults
Other arguments are forwarded to gpu_calibrator.
HELP
}

fail() { echo "ERROR $*" >&2; exit 1; }

select_arch() {
    local cc=""
    if command -v nvidia-smi >/dev/null; then
        cc=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null |
             awk 'NR==1 {print $1}' || true)
    fi
    case "$cc" in
        9.0) arch=${GPU_ARCH:-sm_90a} ;;
        10.0) arch=${GPU_ARCH:-sm_100a} ;;
        *) arch=${GPU_ARCH:-sm_103a} ;;
    esac
    if [[ $cc == 10.3 && $arch != sm_103a ]]; then
        fail "B300 requires native sm_103a, got $arch"
    fi
    [[ $arch =~ ^sm_[0-9]+a$ ]] || fail "invalid architecture $arch"
}

build_and_verify() {
    local build=${BUILD_DIR:-build} jobs=${JOBS:-$(nproc)}
    [[ $jobs =~ ^[1-9][0-9]*$ ]] || fail "invalid job count $jobs"
    [[ $build =~ ^[a-zA-Z0-9_./-]+$ ]] || fail "unsupported build path $build"
    local tool
    for tool in nvcc cuobjdump make python3; do
        command -v "$tool" >/dev/null || fail "missing $tool"
    done
    bin="$build/gpu_calibrator"
    # Rebuild with the requested architecture even if a previous build exists.
    # Keep unrelated files and previous outputs in the build tree intact.
    make -B -j"$jobs" GPU_ARCH="$arch" BUILD_DIR="$build"
    cuobjdump --list-elf "$bin" | grep -F "$arch" >/dev/null ||
        fail "no native $arch ELF found in $bin"
    python3 scripts/verify_isa.py "$bin" --arch "$arch"
}

choose_outputs() {
    local dir=${PROFILE_DIR:-profiles}
    if [[ -n $raw ]]; then
        model="${raw%.json}_modeler.json"
    elif (( quick )); then
        raw="$dir/b300_quick_profile.json"
        model="$dir/b300_quick_modeler_profile.json"
    else
        raw="$dir/b300_${arch}_profile.json"
        model="$dir/b300_modeler_profile.json"
    fi
    mkdir -p -- "$(dirname -- "$raw")"
    for path in "$raw" "$model" "${raw%.json}.samples.csv"; do
        [[ ! -e $path && ! -L $path ]] || fail "existing $path; select a fresh PROFILE_DIR or --output"
    done
}

verify_only=0
quick=0
raw=""
args=()
while (( $# )); do
    case "$1" in
        --help|-h) usage; exit ;;
        --verify-only) verify_only=1 ;;
        --quick) quick=1; args+=("$1") ;;
        --output) raw=${2:?--output needs a path}; shift ;;
        *) args+=("$1") ;;
    esac
    shift
done
select_arch
if (( ! verify_only )); then choose_outputs; fi
build_and_verify
if (( verify_only )); then exit 0; fi
export B300_SAMPLES="${B300_SAMPLES:-${raw%.json}.samples.csv}"
"$bin" --suite all "${args[@]}" --output "$raw"
python3 fitters/b300_profile_fitter.py --input "$raw" --output "$model"
printf 'Raw results  %s\nFitted model %s\n' "$raw" "$model"
