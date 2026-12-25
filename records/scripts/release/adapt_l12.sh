#!/bin/bash
# adapt_l12.sh MODEL SEED GPU: teach runs/models/MODEL the ten labelled frames of L12 and
# track its recording with the result (from the repository; labels_project.py first)
set -e
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$3 OMP_NUM_THREADS=4 PYTHONPATH=src
new=runs/adapted/l12/$1-l12-s$2
nice .venv/bin/rat-pose adapt runs/models/$1 runs/adapted/l12/labels10 --animal L12 --out $new --seed $2
nice .venv/bin/rat-pose track $new runs/tracks/final/20240423_L12_02_r1.mp4 --out $new-track
