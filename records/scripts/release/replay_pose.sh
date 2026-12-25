#!/bin/bash
# replay_pose.sh GPU RIG: leave_rig_out_pose.sh for one rig, with --replay: the sure body
# points of epoch 6 of without_RIG (replay_predictions.py without_RIG:6) are trained where
# nobody labelled them. Run name without_RIG_replay; scored like without_RIG, behind
# without_RIG's finder.
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1; rig=$2; name=without_${rig}_replay
cd "$(dirname "$0")/../../.."; R=/path/to/rat-pose
export PYTHONPATH=$PWD/src PATH=$R/.venv/bin:$PATH
python scripts/train_shared.py $name --part pose --epochs 30 --tail-room --vary \
  --repeat-added 10 --scene --mirror --every-split --without-rig $rig \
  --replay $R/runs/replay/without_$rig-6.parquet \
  --workers ${WORKERS:-8} --data $R/data-final --runs $R/runs/shared \
  > $R/runs/$name-pose.log 2>&1
