#!/bin/bash
# check_videos.sh GPU RUN FINDER LIST: tracks each recording of LIST (lines "VIDEO RECORDING")
# with pose 30 of RUN and finder 10 of FINDER, into runs/tracks/RUN-with-FINDER
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=4; run=$2; finder=$3; list=$4
export PYTHONPATH=$(cd "$(dirname "$0")/../../.." && pwd)/src
code=$PYTHONPATH/..; cd /path/to/rat-pose; T=runs/tracks/$run-with-$finder; mkdir -p $T
while read -r video recording; do
  [ -s $T/$video.parquet ] || nice .venv/bin/python $code/scripts/track_video.py $run $recording $T/$video.parquet \
    --pose 30 --finder 10 --finder-run $finder > $T/$video.log 2>&1 < /dev/null
done < $list
