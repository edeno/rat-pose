#!/bin/bash
# leave_rig_out_pose.sh GPU RIG...: the released pose model's training without these rigs,
# to go with the finder of leave_rig_out.sh under the same run name (without_RIG), so that
# the points, not only the finder, can be scored in a rig neither part has seen.
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1; name=without_$2; shift 1
cd "$(dirname "$0")/../../.."; R=/path/to/rat-pose
export PYTHONPATH=$PWD/src PATH=$R/.venv/bin:$PATH
python scripts/train_shared.py $name --part pose --epochs 30 --tail-room --vary \
  --repeat-added 10 --scene --mirror --every-split --without-rig "$@" \
  --workers ${WORKERS:-8} --data $R/data-final --runs $R/runs/shared \
  > $R/runs/$name-pose.log 2>&1
