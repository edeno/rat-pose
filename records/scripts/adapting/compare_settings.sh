#!/bin/bash
# compare_settings.sh GPU RAT [VIDEO...]: adapt all296 to a validation rat with several settings
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1; rat=$2; shift 2
videos=(); [ $# -gt 0 ] && videos=(--videos "$@")
log=runs/adapted/$rat.log; mkdir -p runs/adapted
uv run scripts/adapt_to_animal.py all296 $rat --frames 0 "${videos[@]}" >> $log 2>&1
for frames in 10 50; do for steps in 500 2000; do for rate in 1e-5 3e-5 1e-4; do for share in 0 0.5; do
  uv run scripts/adapt_to_animal.py all296 $rat --frames $frames --steps $steps --rate $rate --base-share $share "${videos[@]}" >> $log 2>&1
done; done; done; done
