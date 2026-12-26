#!/bin/bash
# full_runs.sh GPU LABELS SEED [setting=value ...]: the whole-frame model for six points on
# runs/sleap/LABELS (full_sets.py), with the settings that did best on new rigs before:
# light and size varied, and stopping after 10 epochs without a gain. No empty frames.
gpu=$1 labels=$2 seed=$3; shift 3
i=+data_config.augmentation_config.intensity
g=data_config.augmentation_config.geometric
NAME=${NAME:-single_seed$seed} OMP_NUM_THREADS=4 nice bash "$(dirname "$0")/train.sh" $gpu $labels single_instance \
  $i.brightness_min=0.9 $i.brightness_max=1.1 $i.brightness_p=1.0 \
  $i.contrast_min=0.9 $i.contrast_max=1.1 $i.contrast_p=1.0 \
  $g.scale_min=0.6 $g.scale_max=1.4 \
  trainer_config.early_stopping.patience=10 trainer_config.seed=$seed "$@"
