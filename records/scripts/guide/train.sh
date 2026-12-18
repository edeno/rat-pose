#!/bin/bash
# train.sh GPU RUN EPOCHS SEED [more options]: rigs left out, compared with practice_base296
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1; run=$2; epochs=$3; seed=$4; shift 4
cd "$(dirname "$0")/../../.."; R=/path/to/rat-pose
export PYTHONPATH=$PWD/src PATH=$R/.venv/bin:$PATH
set -e
python scripts/train_shared.py $run --part pose --epochs $epochs --tail-room --vary --practice \
  --repeat-added 10 --data $R/data-296 --seed $seed --runs $R/runs/shared "$@" > $R/runs/$run-pose.log 2>&1
python scripts/choose_snapshot.py $run --finder-run practice_room --data $R/data-296 --runs $R/runs/shared > $R/runs/$run-choose.log 2>&1
