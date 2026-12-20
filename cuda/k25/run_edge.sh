#!/bin/bash
# Correctness of kernel 25 on one B200: sizes on and off the grid of tiles, both layouts of B, and many launches
# of a tile that is cut into 15 pieces (14 clusters add to the same part of C at the same time).
# Every launch is checked against an FP64 product over all of C. Sizes that could hang run in a process of their own.
#   MODAL_PROFILE=fallback uv run modal run cuda/k25/mrun.py --gpu "bash cuda/k25/run_edge.sh" --tag edge --gpu-timeout 235
cd /root
B=/root/runs/k25/bin
nvidia-smi --query-gpu=name,power.limit,temperature.gpu --format=csv,noheader
Q="rounds=1 ms=20 warm=5 before=3 after=3"
run() {
  local limit=$1 layout=$2 sizes=$3 methods=$4; shift 4
  timeout -k 2 $limit $B/bench run $layout $sizes $methods $Q "$@" 2>&1 | grep -vE "^csv|^device|^done"
  echo "exit ${PIPESTATUS[0]} ($layout $sizes)"
}
echo "== nn: sizes on the grid of tiles"
run 40 nn 256x64x256,1024x1024x1024,2048x4096x2048,4096x64x4096,4096x128x4096,4096x4096x4096 blas,k25
echo "== nn: 15 pieces of one tile, all adding at once, and one after the other"
run 30 nn 256x3840x256 blas,k25:xp15:mp1,k25:xp15:mp1:chain before=400 after=400
run 30 nn 1024x1024x1024 k25,k25:chain before=200 after=200
echo "== nn: sizes off the grid"
for s in 8x8x8 1x8x8 257x72x264 300x200x520 512x512x40 511x1000x392 4096x4096x136; do run 15 nn $s blas,k25; done
run 30 nn 129x64x1032,64x4096x4096,1000x512x1896,5000x3000x6000 blas,k25
echo "== nt: B as N x K"
for s in 1x64x1 257x72x263 300x200x519 4096x4096x135; do run 15 nt $s blas,k25; done
run 40 nt 100x512x100,1000x512x1896,1024x1024x1024,128x7168x2112,4096x7168x2112,4096x4096x4096,5000x3000x6001 blas,k25
echo "edge run finished"
