#!/bin/bash
# whole_vary.sh GPU: the whole-image model of finder_needed.sh with the mirroring and the
# extra variation of haunch_pose.sh (heading, light), so that it differs from that model
# in the finder, the start (ImageNet) and the scene only. NAME (next) gives the run
# NAME_whole_vary, with _seedN for SEED=N; LABELS, EPOCHS, IMAGES, DATA (a full path),
# RUNS and LOGS as in finder_needed.sh. MORE holds further options of train_shared.py.
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1; seed=${SEED:-0}
name=${NAME:-next}_whole_vary; [ $seed != 0 ] && name=${name}_seed$seed
cd "$(dirname "$0")/../../.."; R=/path/to/rat-pose
labels=$R/runs/rig_bodies/${LABELS:-next-01}
export PYTHONPATH=$PWD/src PATH=$R/.venv/bin:$PATH
python scripts/train_shared.py $name --part whole --start imagenet --epochs ${EPOCHS:-30} \
  --tail-room --vary --mirror --repeat-added 10 --every-split --standard \
  --extra-labels $labels/train_labels.csv --without-frames $labels/held_frames.csv \
  --seed $seed ${IMAGES:+--images $IMAGES} $MORE \
  --workers ${WORKERS:-8} --data ${DATA:-$R/data-next} --runs ${RUNS:-$R/runs/shared} \
  > ${LOGS:-$R/runs}/$name-whole.log 2>&1
