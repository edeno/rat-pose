#!/bin/bash
# finder_settings.sh GPU NAME EPOCHS [--vary]: a rat finder trained as the scored one
# (`room`: the training rats only, none of the three test rigs), with other settings, to
# compare in the test rigs with rig_points.py. `finder_base` repeats `room` on data-final.
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1; name=$2; epochs=$3; shift 3
cd "$(dirname "$0")/../../.."; R=/path/to/rat-pose
export PYTHONPATH=$PWD/src PATH=$R/.venv/bin:$PATH
python scripts/train_shared.py $name --part detector --epochs $epochs --tail-room "$@" \
  --seed ${SEED:-0} --workers ${WORKERS:-8} --data $R/data-final --runs $R/runs/shared \
  > $R/runs/$name-detector.log 2>&1
