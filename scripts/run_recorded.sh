#!/usr/bin/env bash
# Standalone. Different GPU/suite pairs may share a directory.
set -euo pipefail
set -o noclobber

usage() {
    printf 'Usage: %s CALIBRATOR OUTPUT_DIRECTORY GPU SUITE [extra flags...]\n' "$0" >&2
    exit "${1:-2}"
}
if [[ ${1-} == -h || ${1-} == --help ]]; then usage 0; fi
(( $# >= 4 )) || usage
bin=$1
dir=$2
gpu=$3
suite=$4
shift 4

[[ $gpu =~ ^(0|[1-9][0-9]*)$ && $suite =~ ^[[:alnum:]_]+$ ]] || usage
[[ -f $bin && -x $bin ]] || { printf 'Missing executable %s\n' "$bin" >&2; exit 2; }
for arg in "$@"; do
    case "$arg" in
        --suite|--device|--output) usage ;;
    esac
done
duration=${SUITE_TIMEOUT:-240}
[[ $duration =~ ^([0-9]+([.][0-9]*)?|[.][0-9]+)[smhd]?$ ]] || usage

mkdir -p -- "$dir"
base="$dir/gpu${gpu}_${suite}"
for path in "$base".{log,json,samples.csv,exit}; do
    if [[ -e $path || -L $path ]]; then
        printf 'Refusing to replace %s\n' "$path" >&2
        exit 1
    fi
done
# Claim the log first. A competing launch must not write our status file.
exec > "$base.log" 2>&1
finish() {
    local rc=$?
    printf '%s\n' "$rc" > "$base.exit"
    printf '%s exit=%s\n' "$(date --utc --iso-8601=ns)" "$rc"
    exit "$rc"
}
trap finish EXIT
export CUDA_MODULE_LOADING=EAGER B300_SAMPLES="$base.samples.csv"
cmd=("$bin" --suite "$suite" --device "$gpu" "$@" --output "$base.json")
date --utc --iso-8601=ns
sha256sum -- "$bin"
printf 'CUDA_MODULE_LOADING=EAGER CUDA_DEVICE_ORDER=%q CUDA_VISIBLE_DEVICES=%q B300_SAMPLES=%q\n' \
    "${CUDA_DEVICE_ORDER-<unset>}" "${CUDA_VISIBLE_DEVICES-<unset>}" "$B300_SAMPLES"
printf '%q ' timeout -k 5 "$duration" stdbuf -oL -eL "${cmd[@]}"
printf '\n'
timeout -k 5 "$duration" stdbuf -oL -eL "${cmd[@]}"
python3 -B - "$base.json" "$gpu" "$suite" <<'PY'
import json
import sys

path, gpu, suite = sys.argv[1:]
with open(path, encoding="utf-8") as stream:
    result = json.load(stream)
device = result["device_meta"]
if device["compute_capability"] != "10.3a" or device["device_id"] != int(gpu):
    raise SystemExit(f"Wrong architecture or GPU in {path}")
if result["calibration_environment"]["suite"] != suite or not result["per_probe_telemetry"]:
    raise SystemExit(f"Wrong suite or missing telemetry in {path}")
PY
