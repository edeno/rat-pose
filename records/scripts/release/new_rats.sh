#!/bin/bash
# new_rats.sh GPU BASE: adapt the chosen model to each test rat that has frames set aside for it,
# with 0, 10 and 50 labelled frames and three picks of frames, scored on the rat's other videos
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1; base=$2
cd "$(dirname "$0")/../../.."; R=/path/to/rat-pose
export PYTHONPATH=$PWD/src PATH=$R/.venv/bin:$PATH
for rat in mango sc137 sc157; do
  for setting in "0 0" "10 0" "10 1" "10 2" "50 0" "50 1" "50 2"; do
    read frames seed <<< "$setting"
    python scripts/adapt_to_animal.py $base $rat --frames $frames --steps 500 --rate 3e-5 --base-share 0 \
      --seed $seed --data $R/data-final --runs $R/runs >> $R/runs/adapted/$base-$rat.log 2>&1
  done
done
