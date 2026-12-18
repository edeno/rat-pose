#!/bin/bash
# safer.sh GPU: ways to adapt with few frames that may hurt less, for three picks of frames
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1
for seed in 0 1 2; do for setting in "500 3e-5 0.5" "500 1e-5 0" "500 1e-5 0.5" "200 1e-5 0"; do
  read steps rate share <<< "$setting"
  for frames in 10 20; do for rat in sc142 rs45; do
    videos=(); [ $rat = sc142 ] && videos=(--videos 20260526_sc142_2 20260526_sc142_8)
    name=runs/adapted/all296_${rat}_n${frames}_s${seed}_${steps}_$(python3 -c "print($rate)")_$share
    [ -e $name ] || uv run scripts/adapt_to_animal.py all296 $rat --frames $frames --steps $steps \
      --rate $rate --base-share $share --seed $seed "${videos[@]}" >> runs/adapted/$rat.log 2>&1
  done; done
done; done
