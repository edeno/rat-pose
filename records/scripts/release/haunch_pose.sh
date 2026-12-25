#!/bin/bash
# haunch_pose.sh GPU: the pose model on every rig with the settled hip (the haunch,
# docs/standard-points.md): --standard leaves the dataset's hip labels out, and the
# labels of runs/rig_bodies/$LABELS (rig_bodies/haunch_labels.py) are added; its frames
# kept for scoring are not trained. NAME (haunch) and LABELS (haunch-01) say which run and
# labels; NAME=body LABELS=haunch-02 is the larger round. With _seedN for SEED=N.
# DATA is the dataset (data-final; data-next holds the pictures of extend_dataset.py).
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1; seed=${SEED:-0}
name=${NAME:-haunch}; labels=${LABELS:-haunch-01}; [ $seed != 0 ] && name=${name}_seed$seed
cd "$(dirname "$0")/../../.."; R=/path/to/rat-pose
export PYTHONPATH=$PWD/src PATH=$R/.venv/bin:$PATH
python scripts/train_shared.py $name --part pose --epochs ${EPOCHS:-30} --tail-room --vary \
  --repeat-added 10 --scene --mirror --every-split --standard \
  --extra-labels $R/runs/rig_bodies/$labels/train_labels.csv \
  --without-frames $R/runs/rig_bodies/$labels/held_frames.csv \
  --seed $seed ${IMAGES:+--images $IMAGES} \
  --workers ${WORKERS:-8} --data $R/${DATA:-data-final} --runs ${RUNS:-$R/runs/shared} \
  > ${LOGS:-$R/runs}/$name-pose.log 2>&1
