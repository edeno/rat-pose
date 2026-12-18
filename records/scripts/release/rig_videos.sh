#!/bin/bash
# rig_videos.sh GPU RUN LIST: tracks each recording of LIST (lines "VIDEO RECORDING", from
# rig_videos.py) with pose 30 of RUN and finder 10 of room, into runs/tracks/RUN-test
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1; run=$2; list=$3
export PYTHONPATH=$(cd "$(dirname "$0")/../../.." && pwd)/src
code=$PYTHONPATH/..; cd /path/to/rat-pose; T=runs/tracks/$run-test; mkdir -p $T
while read -r video recording; do
  [ -s $T/$video.parquet ] || .venv/bin/python $code/scripts/track_video.py $run $recording $T/$video.parquet \
    --pose 30 --finder 10 --finder-run room > $T/$video.log 2>&1 < /dev/null
done < $list
