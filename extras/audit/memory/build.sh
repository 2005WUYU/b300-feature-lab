#!/usr/bin/env bash
# Build into a new directory and keep a copy of the compiled sources.
set -euo pipefail
set -o noclobber
[[ $# == 1 ]] || { echo "Usage: $0 NEW_BUILD_DIR" >&2; exit 2; }
src=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
mkdir -- "$1"
cp "$src"/{memory.cu,common.cuh} "$1/"
cd "$1"
nvcc --version > toolchain.txt
nvcc -O3 -std=c++17 -arch=sm_103a -Xptxas=-v -lineinfo memory.cu -o memory -lcuda >build.log 2>&1
cuobjdump -sass memory > memory.sass
sha256sum common.cuh memory.cu memory memory.sass > manifest.sha256
