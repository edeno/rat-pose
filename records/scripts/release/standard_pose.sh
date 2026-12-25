#!/bin/bash
# standard_pose.sh GPU RIG: leave_rig_out_pose.sh for one rig with --standard: only labels
# of the standard set of points are trained (docs/standard-points.md). Run name
# without_RIG_standard, with _seedN for SEED=N; scored like without_RIG, behind its finder.
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1; rig=$2; seed=${SEED:-0}
name=without_${rig}_standard; [ $seed != 0 ] && name=${name}_seed$seed
cd "$(dirname "$0")/../../.."; R=/path/to/rat-pose
export PYTHONPATH=$PWD/src PATH=$R/.venv/bin:$PATH
python scripts/train_shared.py $name --part pose --epochs ${EPOCHS:-30} --tail-room --vary \
  --repeat-added 10 --scene --mirror --every-split --without-rig $rig --standard \
  --seed $seed ${IMAGES:+--images $IMAGES} \
  --workers ${WORKERS:-8} --data $R/data-final --runs ${RUNS:-$R/runs/shared} \
  > $R/runs/$name-pose.log 2>&1
