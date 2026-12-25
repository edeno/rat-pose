#!/bin/bash
# whole_frame.sh GPU whole|pose: is finding the rat and cropping better than one model on
# the whole image? Both on the training split of data-final, from ImageNet, 30 epochs, with
# DeepLabCut's own image changes for each kind. SEED=1 gives the run NAME_seed1.
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1; part=$2
name=whole_frame; [ $part = pose ] && name=crop_plain
seed=${SEED:-0}; [ $seed != 0 ] && name=${name}_seed$seed
cd "$(dirname "$0")/../../.."; R=/path/to/rat-pose
export PYTHONPATH=$PWD/src PATH=$R/.venv/bin:$PATH
python scripts/train_shared.py $name --part $part --start imagenet --epochs 30 --tail-room \
  --repeat-added 10 --seed $seed --workers 8 \
  --data $R/data-final --runs $R/runs/shared > $R/runs/$name-$part.log 2>&1
