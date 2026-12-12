#!/usr/bin/env bash
set -euo pipefail
cd "$1/replay"
printf "file '%s.mp4'\n" original test_02 holdout_01 holdout_05 dev_00 > files.txt
cat >chapters.ffmeta <<'META'
;FFMETADATA1
title=G1 步行对照 · 四个检查点
[CHAPTER]
TIMEBASE=1/1000
START=0
END=4840
title=原始步行
[CHAPTER]
TIMEBASE=1/1000
START=4840
END=13680
title=侧移与俯身 · test_02
[CHAPTER]
TIMEBASE=1/1000
START=13680
END=22520
title=快速换向 · holdout_01
[CHAPTER]
TIMEBASE=1/1000
START=22520
END=27360
title=斜向步行 · holdout_05
[CHAPTER]
TIMEBASE=1/1000
START=27360
END=32200
title=后退步行 · dev_00
META
ffmpeg -v error -y -f concat -safe 0 -i files.txt -i chapters.ffmeta -map 0:v -map_metadata 1 -map_chapters 1 -c copy -movflags +faststart G1-walk-comparison.mp4
ffprobe -v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate,nb_frames,duration -show_entries chapter=start_time,end_time -of csv G1-walk-comparison.mp4
ffmpeg -v error -xerror -threads 2 -i G1-walk-comparison.mp4 -map 0:v -f null -
sha256sum G1-walk-comparison.mp4
