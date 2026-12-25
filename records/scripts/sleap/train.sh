#!/bin/bash
# train.sh GPU LABELS KIND [setting=value ...]: train one SLEAP model on runs/sleap/LABELS.
# KIND is single_instance (one model on the whole frame, what SLEAP's config generator
# picks for our frames), or centroid or centered_instance (the two halves of
# find-then-crop). The config is SLEAP's own (`sleap-nn config --auto`) with these changes:
#   colour kept (the generator assumes grey; the two LEDs differ by colour),
#   rotation by any angle (their advice for a camera overhead),
#   our validation rats, not a random tenth of the frames,
#   images cached in memory with loader workers (their advice for speed).
# NAME=... names the run (default KIND); more settings can follow KIND.
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1; labels=$2; kind=$3; shift 3
R=/path/to/rat-pose; D=$R/runs/sleap/$labels; name=${NAME:-$kind}
cd $D || exit 1
export PATH=$R/.venv-sleap/bin:$PATH
case $kind in
  single_instance) config=auto.yaml  # no --pipeline: the kind and its settings are their pick
    [ -f $config ] || sleap-nn config train.slp --auto -o $config
    grep -q "single_instance:" $config || { echo "the generator did not pick $kind"; exit 1; } ;;
  centroid|centered_instance) config=auto_topdown_$kind.yaml
    [ -f $config ] || sleap-nn config train.slp --auto --pipeline topdown -o auto_topdown.yaml ;;
  *) echo "KIND is single_instance, centroid or centered_instance"; exit 1 ;;
esac
geo=data_config.augmentation_config.geometric
sleap-nn train --config $config \
  "data_config.train_labels_path=[$D/train.slp]" "data_config.val_labels_path=[$D/val.slp]" \
  data_config.preprocessing.ensure_rgb=true model_config.backbone_config.unet.in_channels=3 \
  $geo.rotation_min=-180 $geo.rotation_max=180 \
  data_config.data_pipeline_fw=torch_dataset_cache_img_memory \
  trainer_config.train_data_loader.num_workers=8 trainer_config.val_data_loader.num_workers=8 \
  trainer_config.enable_progress_bar=false trainer_config.visualize_preds_during_training=false \
  trainer_config.ckpt_dir=$D/models trainer_config.run_name=$name "$@" > $D/$name.log 2>&1
