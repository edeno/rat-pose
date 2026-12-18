#!/bin/bash
# train.sh GPU RUN SEED [more options]: the pose model of `all296` on the corrected labels, and its validation scores
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1; run=$2; seed=$3; shift 3
cd "$(dirname "$0")/../../.."; R=/path/to/rat-pose
export PYTHONPATH=$PWD/src PATH=$R/.venv/bin:$PATH
set -e
python scripts/train_shared.py $run --part pose --epochs 30 --tail-room --vary \
  --repeat-added 10 --data $R/data-final --seed $seed --runs $R/runs/shared "$@" > $R/runs/$run-pose.log 2>&1
python scripts/choose_snapshot.py $run --finder-run room --data $R/data-final --runs $R/runs/shared > $R/runs/$run-choose.log 2>&1
