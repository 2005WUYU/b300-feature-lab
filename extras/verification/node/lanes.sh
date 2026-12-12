#!/bin/bash
set -euo pipefail
n=extras/verification/node
d=$1
mkdir "$d/lanes"
python3 "$n/lanes.py" "$d/lanes" prepare
for case in identical zeros other one two four eight again;do
    "$d/round" "$d/lanes/$case"
done
python3 "$n/lanes.py" "$d/lanes" analyze
