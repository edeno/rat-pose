#!/bin/bash
# train.sh GPU RUN SEED [--scene]: the pose model of `all296`, and its validation scores
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1; run=$2; seed=$3; shift 3
set -e
uv run scripts/train_shared.py $run --part pose --epochs 30 --tail-room --vary \
  --repeat-added 10 --data data-296 --seed $seed "$@" > runs/$run-pose.log 2>&1
uv run scripts/choose_snapshot.py $run --finder-run room --data data-296 > runs/$run-choose.log 2>&1
