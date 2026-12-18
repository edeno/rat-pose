#!/bin/bash
# whole.sh GPU RUN... : tracks the four whole validation videos with pose 30, finder 10 of room
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1; shift
export PYTHONPATH=$(cd "$(dirname "$0")/../../.." && pwd)/src
code=$PYTHONPATH/..; cd /path/to/rat-pose; T=runs/tracks
for run in "$@"; do mkdir -p $T/$run
for v in 20250729_RS45_02_r1 20250804_RS45_02_r1 20251116_SC131_02_r1 20260526_SC142_02_r1; do
  [ -s $T/$run/$v.parquet ] || .venv/bin/python $code/scripts/track_video.py $run $T/first/$v.mp4 $T/$run/$v.parquet --pose 30 --finder 10 --finder-run room > $T/$run/$v.log 2>&1
done; done
