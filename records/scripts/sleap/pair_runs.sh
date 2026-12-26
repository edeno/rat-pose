#!/bin/bash
# pair_runs.sh GPU PART SEED [setting=value ...]: one half of find-then-crop for six points
# on runs/sleap/six_full, PART centroid (finds the rat) or centered_instance (places the
# points in a crop around it). As the whole-frame run long_pre (long_runs.txt): light and
# size varied, 1,000 steps an epoch, patience 10, the pretrained ConvNeXtV2 nano.
# Both halves centre on the middle of the box around the points. The crop is 512 pixels,
# which holds 99% of the training rats (tail included, once SLEAP has matched the frame
# sizes), and its target is as wide as the whole-frame model's.
gpu=$1 part=$2 seed=$3; shift 3
i=+data_config.augmentation_config.intensity
g=data_config.augmentation_config.geometric
b=model_config.backbone_config
h=model_config.head_configs.$part.confmaps
extra=()
[ $part = centered_instance ] && extra=(data_config.preprocessing.crop_size=512 $h.sigma=7.5)
NAME=${NAME:-pair_${part}_seed$seed} OMP_NUM_THREADS=4 nice bash "$(dirname "$0")/train.sh" $gpu six_full $part \
  $i.brightness_min=0.9 $i.brightness_max=1.1 $i.brightness_p=1.0 \
  $i.contrast_min=0.9 $i.contrast_max=1.1 $i.contrast_p=1.0 \
  $g.scale_min=0.6 $g.scale_max=1.4 \
  trainer_config.early_stopping.patience=10 trainer_config.seed=$seed \
  ++trainer_config.train_steps_per_epoch=1000 trainer_config.max_epochs=100 \
  trainer_config.train_data_loader.num_workers=6 trainer_config.val_data_loader.num_workers=2 \
  $b.unet=null ++$b.pretrained.source=hf \
  ++$b.pretrained.model_name=facebook/convnextv2-nano-22k-224 ++$b.pretrained.in_channels=3 \
  $h.centroid_method=bbox_center $h.output_stride=2 "${extra[@]}" "$@"
