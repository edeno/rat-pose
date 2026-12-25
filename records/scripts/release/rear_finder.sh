#!/bin/bash
# rear_finder.sh GPU: the rat finder on every rig, taught only by boxes that reach the back
# end of the body. The body labels of runs/rig_bodies/$LABELS give such boxes to rigs that
# people labelled down to the lights or shoulders; its frames kept for scoring are not
# trained. NAME (release_rear) says which run; frames we labelled ourselves come 5 times.
# HEAD_RIGS names rigs too dark to see the body, taught by boxes around the lights.
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1; seed=${SEED:-0}
name=${NAME:-release_rear}; labels=${LABELS:-haunch-02}; [ $seed != 0 ] && name=${name}_seed$seed
cd "$(dirname "$0")/../../.."; R=/path/to/rat-pose
export PYTHONPATH=$PWD/src PATH=$R/.venv/bin:$PATH
python scripts/train_shared.py $name --part detector --epochs ${EPOCHS:-10} --tail-room --vary \
  --repeat-added 5 --every-split --standard ${HEAD_RIGS:+--head-rigs $HEAD_RIGS} \
  --extra-labels $R/runs/rig_bodies/$labels/train_labels.csv \
  --without-frames $R/runs/rig_bodies/$labels/held_frames.csv \
  --seed $seed ${IMAGES:+--images $IMAGES} \
  --workers ${WORKERS:-8} --data $R/${DATA:-data-final} --runs ${RUNS:-$R/runs/shared} \
  > ${LOGS:-$R/runs}/$name-detector.log 2>&1
