#!/usr/bin/env bash
set -euo pipefail

# One-click B300 (Blackwell Ultra, sm_103a / sm_100a) calibration & Phase-2 profile fitting script.
# Usage:
#   ./run_b300_calibration.sh             # Full B300 calibration + SASS audit + profile fitting
#   ./run_b300_calibration.sh --quick     # Fast verification run (~1-3 min)
#   GPU_ARCH=sm_100a ./run_b300_calibration.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

QUICK_MODE=0
EXTRA_ARGS=()
for arg in "$@"; do
    case "$arg" in
        --quick)
            QUICK_MODE=1
            EXTRA_ARGS+=("--quick")
            ;;
        *)
            EXTRA_ARGS+=("$arg")
            ;;
    esac
done

echo "============================================================"
echo "  NVIDIA B300 (Blackwell Ultra) Hardware Performance Calibrator"
echo "============================================================"

if ! command -v nvcc >/dev/null 2>&1; then
    echo "[ERROR] nvcc not found in PATH. Please load CUDA Toolkit 12.9+ / 13.0+ module first." >&2
    exit 1
fi

echo "[1/5] Environment Check:"
nvcc --version | head -n 4
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi -L || true
    nvidia-smi --query-gpu=name,compute_cap,memory.total,clocks.max.sm,clocks.max.mem --format=csv,noheader || true
fi

# Auto-select architecture from GPU compute_cap + nvcc capability unless GPU_ARCH is overridden
TARGET_ARCH="${GPU_ARCH:-}"
if [ -z "${TARGET_ARCH}" ]; then
    CC_CAP=""
    if command -v nvidia-smi >/dev/null 2>&1; then
        CC_CAP="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '[:space:]' || true)"
    fi
    if [ "${CC_CAP}" = "10.0" ]; then
        TARGET_ARCH="sm_100a"
    elif [ "${CC_CAP}" = "9.0" ]; then
        TARGET_ARCH="sm_90a"
    elif nvcc --list-gpu-arch 2>/dev/null | grep -q "compute_103" || nvcc --help 2>/dev/null | grep -q "sm_103a"; then
        TARGET_ARCH="sm_103a"
    else
        echo "[WARN] Installed nvcc does not list sm_103a (requires CUDA 12.9+); falling back to sm_100a."
        TARGET_ARCH="sm_100a"
    fi
fi

echo ""
echo "[2/5] Building gpu_calibrator for ${TARGET_ARCH} (17 CUDA TUs, -O3 -std=c++17) ..."
JOBS="$(command -v nproc >/dev/null 2>&1 && nproc || echo 8)"
make clean >/dev/null 2>&1 || true
make -j"${JOBS}" GPU_ARCH="${TARGET_ARCH}"

echo ""
echo "[3/5] Running 100% Template-Instance ISA/SASS Verification (--arch ${TARGET_ARCH}) ..."
python3 scripts/verify_isa.py build/gpu_calibrator --arch "${TARGET_ARCH}"

mkdir -p profiles
if [ "${QUICK_MODE}" -eq 1 ]; then
    RAW_JSON="profiles/b300_quick_profile.json"
    MODEL_JSON="profiles/b300_quick_modeler_profile.json"
else
    RAW_JSON="profiles/b300_${TARGET_ARCH}_profile.json"
    MODEL_JSON="profiles/b300_modeler_profile.json"
fi

echo ""
echo "[4/5] Running B300 Calibration Suite -> ${RAW_JSON} ..."
./build/gpu_calibrator --suite all "${EXTRA_ARGS[@]}" --output "${RAW_JSON}"

echo ""
echo "[5/5] Fitting Phase-2 HardwareProfile -> ${MODEL_JSON} ..."
PYTHONPATH="${SCRIPT_DIR}/fitters" python3 fitters/b300_profile_fitter.py \
    --input "${RAW_JSON}" \
    --output "${MODEL_JSON}"

echo ""
echo "[DONE] B300 calibration & profile fitting completed successfully!"
echo "  - Raw probe telemetry : ${SCRIPT_DIR}/${RAW_JSON}"
echo "  - Modeler profile JSON: ${SCRIPT_DIR}/${MODEL_JSON}"
