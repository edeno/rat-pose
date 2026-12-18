#!/bin/bash
# other_frames.sh GPU RAT [VIDEO...]: the chosen settings with other labelled frames
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1; rat=$2; shift 2
videos=(); [ $# -gt 0 ] && videos=(--videos "$@")
for seed in 1 2; do for frames in 10 50; do
  uv run scripts/adapt_to_animal.py all296 $rat --frames $frames --steps 500 --rate 3e-5 --base-share 0 --seed $seed "${videos[@]}" >> runs/adapted/$rat.log 2>&1
done; done
