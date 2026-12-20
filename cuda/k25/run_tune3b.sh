#!/bin/bash
# Third tuning run, part b: the pieces of a tile when there are fewer tiles than clusters, where the cycles of a short
# launch go, and the checks of sizes off the grid of tiles after the change of the plan's layout on the device.
#   MODAL_PROFILE=fallback uv run modal run cuda/k25/mrun.py --gpu "bash cuda/k25/run_tune3b.sh" --tag tune3b --gpu-timeout 235
cd /root
B=/root/runs/k25/bin
nvidia-smi --query-gpu=name,power.limit,temperature.gpu --format=csv,noheader
Q="rounds=3 ms=100 warm=40 before=1 after=1"
run() {
  local limit=$1 layout=$2 sizes=$3 methods=$4; shift 4
  timeout -k 2 $limit $B/bench run $layout $sizes $methods $Q "$@" 2>&1 | grep -vE "^device|^done|^check .* 0 with errors"
  echo "exit ${PIPESTATUS[0]} ($layout $sizes)"
}
echo "== fewer tiles than clusters"
run 40 nn 1024x4096x1024,1024x8192x1024,512x8192x512,2048x4096x2048 blas,k22,k25,k25:d1,k25:head0,k25:head5,k25:head20,k25:pieces2,k25:rm2
echo "== where the cycles go"
for a in "2048x512x2048 k25" "1024x8192x1024 k25,k25:d1,k25:head0" "4096x4096x4096 k25" "256x64x256 k25" "4096x2048x4096 k25:d4,k25:d5"; do
  set -- $a
  timeout -k 2 20 $B/bench_trace trace nn $1 $2 2>&1 | grep -E "^trace|^plan|rror"
done
echo "== more than 80 items for a cluster, and the checks off the grid"
E="rounds=1 ms=20 warm=5 before=3 after=3"
run 25 nn 8192x64x8192 blas,k25:cl8,k25 $E
run 20 nn 256x3840x256 blas,k25:pieces15:mp1:head0,k25:pieces15:mp1:head0:chain rounds=1 ms=20 warm=5 before=300 after=300
run 30 nn 8x8x8,1x8x8,257x72x264,300x200x520,512x512x40,511x1000x392,4096x4096x136,129x64x1032,64x4096x4096 blas,k25 $E
run 40 nt 8x8x8,1x64x4,257x72x264,300x200x516,4096x4096x136,100x512x100,129x64x1028,64x4096x4096,128x7168x2112,5000x3000x6004 blas,k25 $E
echo "== C wider than tall, with the two lists: runs along rows (tr0) or along columns (tr1, what the default takes)"
run 50 nn 8192x2048x4096,4096x2048x8192,2048x1024x8192 blas,k22,k25:d4,k25:g2:d4,k25:g2:d5,k25:g2:d4:tr0,k25:g2:d4:tr1
echo "tune3b finished"
