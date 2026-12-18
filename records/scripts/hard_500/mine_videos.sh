#!/bin/bash
# Track five minutes from the middle of every recording in runs/mining/videos.csv.
# Run one per GPU, on any machine: each takes the next recording nobody has claimed.
# The first 47 were tracked with practice_vary (pose 30) and the finder of practice (10).
# usage: mine_videos.sh GPU
cd "$(dirname "$0")/../../.." || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1
tail -n +2 runs/mining/videos.csv |
while IFS=, read -r name animal place kind file; do
  out=runs/mining/$name
  mkdir "$out.claimed" 2> /dev/null || continue
  ffmpeg -nostdin -y -v error -framerate 30 -i "$file" -c copy "$out-whole.mp4" || continue
  long=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$out-whole.mp4")
  start=$(awk -v d="$long" 'BEGIN { s = d / 2 - 150; print (s > 0 ? s : 0) }')
  ffmpeg -nostdin -y -v error -ss "$start" -i "$out-whole.mp4" -t 300 -c copy "$out.mp4"
  rm "$out-whole.mp4"
  echo "== $name $long s, from $start"
  ~/.local/bin/uv run scripts/track_video.py added_without_a "$out.mp4" "$out.parquet" \
    --pose 30 --finder 10 --finder-run room < /dev/null 2> "$out.log" || echo "failed $name"
done
echo "all done"
