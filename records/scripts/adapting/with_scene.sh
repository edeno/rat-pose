#!/bin/bash
# with_scene.sh GPU BASE: adapt a model that looks at the empty scene, with the chosen settings
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1; base=$2
cd "$(dirname "$0")/../../.."; R=/path/to/rat-pose
export PYTHONPATH=$PWD/src PATH=$R/.venv/bin:$PATH
for rat in rs45 sc142; do
  videos=(); [ $rat = sc142 ] && videos=(--videos 20260526_sc142_2 20260526_sc142_8)
  for setting in "0 0" "10 0" "10 1" "10 2" "50 0" "50 1" "50 2"; do
    read frames seed <<< "$setting"
    python scripts/adapt_to_animal.py $base $rat --frames $frames --steps 500 --rate 3e-5 --base-share 0 \
      --seed $seed --data $R/data-296 --runs $R/runs "${videos[@]}" >> $R/runs/adapted/$base-$rat.log 2>&1
  done
done
