#!/bin/bash
# known_rig.sh GPU BASE RAT...: does continuing the rat finder harm a rat in a rig the finder
# knows? The validation rats with 10 and 50 labelled frames, pose alone and with the finder
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1; base=$2; shift 2
cd "$(dirname "$0")/../../.."; R=/path/to/rat-pose
export PYTHONPATH=$PWD/src PATH=$R/.venv/bin:$PATH
for rat in "$@"; do
  videos=(); [ $rat = sc142 ] && videos=(--videos 20260526_sc142_2 20260526_sc142_8)
  for setting in "0 0" "10 0" "10 300" "50 0" "50 300"; do
    read frames finder <<< "$setting"
    python scripts/adapt_to_animal.py $base $rat --frames $frames --steps 500 --rate 3e-5 --base-share 0 \
      --finder-steps $finder --data $R/data-final --runs $R/runs "${videos[@]}" >> $R/runs/adapted/$base-$rat.log 2>&1
  done
done
