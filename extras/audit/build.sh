#!/usr/bin/env bash
# Build diagnostics without executing any GPU code.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
dst=$(realpath "${1:?usage: build.sh NEW_DIRECTORY}")
mkdir -- "$dst"
flags=(-std=c++17 -O3 -lineinfo -gencode arch=compute_103a,code=sm_103a --expt-relaxed-constexpr -I"$here/../../include")

compile() {
    local source=$1 name
    name=$(basename "$source" .cu)
    nvcc "${flags[@]}" "$here/$source" -o "$dst/$name" > "$dst/$name.build.log" 2>&1 ||
        { head -n 12 "$dst/$name.build.log" >&2; return 1; }
    cuobjdump -sass "$dst/$name" > "$dst/$name.sass"
}

compile tcgen05/long.cu
compile tcgen05/scale.cu
compile unique.cu
unset PYTHONOPTIMIZE
python3 "$here/tcgen05/cases.py" > "$dst/cases.txt"
python3 "$here/tcgen05/sass_check.py" "$dst"
(cd "$dst" && sha256sum long scale unique cases.txt > SHA256SUMS)
