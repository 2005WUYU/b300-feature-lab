#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
dst=$(realpath -m "$1")
mkdir "$dst"
for variant in refined zero;do
  bash "$variant/run.sh" "$dst/$variant"
done
python3 analyze.py "$dst" | tee "$dst/validation.log"
