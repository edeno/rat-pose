#!/bin/bash
# bodies_pose.sh GPU RIG: standard_pose.sh for one rig, with the body points Claude added
# to training-side frames of the other rigs (runs/rig_bodies/std-train-01/labels.csv; the
# left-out rig's frames are not trained, so its labels there are not used). Run name
# without_RIG_bodies, with _seedN for SEED=N; scored like without_RIG, behind its finder.
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1; rig=$2; seed=${SEED:-0}
name=without_${rig}_bodies; [ $seed != 0 ] && name=${name}_seed$seed
cd "$(dirname "$0")/../../.."; R=/path/to/rat-pose
export PYTHONPATH=$PWD/src PATH=$R/.venv/bin:$PATH
python scripts/train_shared.py $name --part pose --epochs ${EPOCHS:-30} --tail-room --vary \
  --repeat-added 10 --scene --mirror --every-split --without-rig $rig --standard \
  --extra-labels $R/runs/rig_bodies/std-train-01/labels.csv \
  --seed $seed ${IMAGES:+--images $IMAGES} \
  --workers ${WORKERS:-8} --data $R/data-final --runs ${RUNS:-$R/runs/shared} \
  > ${LOGS:-$R/runs}/$name-pose.log 2>&1
