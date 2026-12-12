#!/bin/bash
set -eu
D=$1
nvcc -O3 -arch=sm_103a -std=c++17 -Iinclude extras/extended/node/clusters.cu -o "$D/build/clusters" > "$D/logs/clusters_build.log" 2>&1
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 "$D/build/clusters" "$D/features" 2> "$D/logs/clusters.log"
python3 - "$D" <<'PY'
import csv,sys,json,pathlib
d=pathlib.Path(sys.argv[1])/'features'
with (d/'clusters.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames='gpu threads_per_cta dynamic_smem_kib cluster_ctas max_active_clusters max_active_ctas unclustered_ctas_per_sm cta_fraction_vs_unclustered'.split())
 w.writeheader()
 for g in range(8):
  for r in json.loads((d/f'clusters{g}.json').read_text()):
   w.writerow(dict(gpu=g,**r))
PY
