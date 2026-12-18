#!/bin/bash
# judge_all.sh ROOT FOLDER GPU GPU GPU GPU: lets six models judge the training labels
cd "$(dirname "$0")/../../.."; R=$1; out=$2; mkdir -p $out $out-logs; gpus=(${@:3})
export PYTHONPATH=$PWD/src CUDA_DEVICE_ORDER=PCI_BUS_ID OMP_NUM_THREADS=4; n=0
for m in "all296 6" "all296_seed1 6" "added_none 6" "added_none_seed1 6" \
  "practice_vary_room 30" "practice_vary_room384 30"; do
  CUDA_VISIBLE_DEVICES=${gpus[$((n++ % 4))]} $R/.venv/bin/python \
    records/scripts/label_check/judge_labels.py $R $m $out > $out-logs/${m% *}.log 2>&1 &
done
wait; ls $out
