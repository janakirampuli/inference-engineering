#!/bin/bash
# Which plan is fastest at which size: whole tiles (d1), pairs of clusters that share a cut tile (d2), cuts at
# every end of a run (d3), and 2, 4 or 8 pieces of a tile when there are fewer tiles than clusters (xp).
# Kernel 22 and kernel 24 run beside kernel 25 where they apply.
#   MODAL_PROFILE=fallback uv run modal run cuda/k25/mrun.py --gpu "bash cuda/k25/run_tune1.sh" --tag tune1 --gpu-timeout 235
cd /root
B=/root/runs/k25/bin
nvidia-smi --query-gpu=name,power.limit,temperature.gpu --format=csv,noheader
Q="rounds=3 ms=100 warm=40 before=1 after=1"
run() {
  local limit=$1 layout=$2 sizes=$3 methods=$4; shift 4
  timeout -k 2 $limit $B/bench run $layout $sizes $methods $Q "$@" 2>&1 | grep -vE "^device|^done|^check .* 0 with errors"
  echo "exit ${PIPESTATUS[0]} ($layout $sizes)"
}
echo "== 4096 cubed: kernel 24 beside kernel 25"
run 40 nn 4096x4096x4096 blas,lt,k24,k25,k25:g2,k25:d3,k25:df0 rounds=5 ms=150
echo "== few tiles"
run 40 nn 1024x1024x1024,1024x4096x1024,1024x8192x1024 blas,k22,k25,k25:d1,k25:xp2,k25:xp8
echo "== 32 and 64 tiles"
run 40 nn 1000x512x1896,2048x512x2048,2048x2048x2048,2048x4096x2048 blas,k22,k25,k25:d1,k25:d2,k25:d3
echo "== 144 to 272 tiles"
run 50 nn 3072x3072x3072,4096x7168x2112,4096x1024x4096,4000x4096x4104 blas,k22,k25:d1,k25:d2,k25:d3,k25:d3:q16
echo "== large"
run 50 nn 6144x6144x6144,8192x8192x8192 blas,k22,k25,k25:d1,k25:d3,k25:wave0:band8,k25:wave0:band1
echo "tune1 finished"
