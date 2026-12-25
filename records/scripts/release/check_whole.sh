#!/bin/bash
# check_whole.sh GPU RUN LIST: tracks each recording of LIST (lines "VIDEO RECORDING") with
# epoch 30 of RUN, a whole-image model without a finder, into runs/tracks/RUN
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=4; run=$2; list=$3
export PYTHONPATH=$(cd "$(dirname "$0")/../../.." && pwd)/src
code=$PYTHONPATH/..; cd /path/to/rat-pose; T=runs/tracks/$run; mkdir -p $T
while read -r video recording; do
  [ -s $T/$video.parquet ] || nice .venv/bin/python $code/scripts/track_video.py $run $recording $T/$video.parquet \
    --pose 30 --whole > $T/$video.log 2>&1 < /dev/null
done < $list
