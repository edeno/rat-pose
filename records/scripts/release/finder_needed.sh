#!/bin/bash
# finder_needed.sh GPU whole|pose: is the rat finder needed? The question of
# whole_frame.sh again, on the data and settled labels of haunch_pose.sh: one model on
# the whole image (NAME_whole) and its fair partner, a crop model to run behind a finder
# (NAME_crop). Both from ImageNet with DeepLabCut's own image changes for each kind, as
# the start, scene, mirroring and extra variation of haunch_pose.sh do not exist for the
# whole image. NAME, LABELS, SEED, EPOCHS, IMAGES, RUNS, LOGS as in haunch_pose.sh; DATA is
# a full path, as a server that reads the lab's disk slowly needs a copy (local_data.py).
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1; part=$2; seed=${SEED:-0}
name=${NAME:-next}_crop; [ $part = whole ] && name=${NAME:-next}_whole
[ $seed != 0 ] && name=${name}_seed$seed
cd "$(dirname "$0")/../../.."; R=/path/to/rat-pose
labels=$R/runs/rig_bodies/${LABELS:-next-01}
export PYTHONPATH=$PWD/src PATH=$R/.venv/bin:$PATH
python scripts/train_shared.py $name --part $part --start imagenet --epochs ${EPOCHS:-30} \
  --tail-room --repeat-added 10 --every-split --standard \
  --extra-labels $labels/train_labels.csv --without-frames $labels/held_frames.csv \
  --seed $seed ${IMAGES:+--images $IMAGES} \
  --workers ${WORKERS:-8} --data ${DATA:-$R/data-next} --runs ${RUNS:-$R/runs/shared} \
  > ${LOGS:-$R/runs}/$name-$part.log 2>&1
