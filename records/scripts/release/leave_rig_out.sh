#!/bin/bash
# leave_rig_out.sh GPU NAME RIG...: the released rat finder's training without these rigs,
# to see how it finds the rat in a rig it has not seen. SEED=1 gives run without_NAME_seed1.
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1; name=without_$2; shift 2
seed=${SEED:-0}; [ $seed != 0 ] && name=${name}_seed$seed
cd "$(dirname "$0")/../../.."; R=/path/to/rat-pose
export PYTHONPATH=$PWD/src PATH=$R/.venv/bin:$PATH
python scripts/train_shared.py $name --part detector --epochs ${EPOCHS:-10} --tail-room \
  --every-split --without-rig "$@" --seed $seed --workers ${WORKERS:-8} ${EXTRA:-} \
  --data $R/data-final --runs $R/runs/shared > $R/runs/$name-detector.log 2>&1
