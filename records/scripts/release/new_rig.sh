#!/bin/bash
# new_rig.sh GPU BASE RIG RAT...: adapt the chosen model to rats in a rig it has not seen, with 0,
# 10 and 50 labelled frames from the rat's first two videos there by name, the rat finder
# continued as well (300 steps at 3e-5), scored on the rat's other videos in that rig
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1; base=$2; rig=$3; shift 3
cd "$(dirname "$0")/../../.."; R=/path/to/rat-pose
export PYTHONPATH=$PWD/src PATH=$R/.venv/bin:$PATH
for rat in "$@"; do
  videos=$(python -c "
import pandas as pd
i = pd.read_parquet('$R/data-final/images.parquet')
print(*sorted(i.video[(i.animal == '$rat') & (i.environment == '$rig')].unique())[:2])")
  for frames in 0 10 50; do
    python scripts/adapt_to_animal.py $base $rat --videos $videos --frames $frames --steps 500 --rate 3e-5 \
      --base-share 0 --finder-steps 300 --data $R/data-final --runs $R/runs >> $R/runs/adapted/$base-$rat.log 2>&1
  done
done
