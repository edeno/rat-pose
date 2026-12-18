#!/bin/bash
# train.sh GPU pose|detector: the model that is given out, trained on every split of data-final
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1; part=$2
cd "$(dirname "$0")/../../.."; R=/path/to/rat-pose
export PYTHONPATH=$PWD/src PATH=$R/.venv/bin:$PATH
options="--part pose --epochs 30 --tail-room --vary --repeat-added 10 --scene --mirror"
[ $part = detector ] && options="--part detector --epochs 10 --tail-room"
python scripts/train_shared.py release $options --every-split --workers 16 \
  --data $R/data-final --runs $R/runs/shared > $R/runs/release-$part.log 2>&1
