#!/bin/bash
# Sizes whose A and B are larger than the L2 cache: the tiles dealt row by row (k25, k25:g2) beside the path in
# bands of 8 rows and waves of 2 tiles (band8:wave2). Sweep part 1 found row by row 17% slower than cuBLAS at
# 12288 x 12288 x 12288, where the path was level with it. This run places the size from which the path is faster.
#   MODAL_PROFILE=fallback uv run modal run cuda/k25/mrun.py --gpu "bash cuda/k25/run_large.sh" --tag large --gpu-timeout 235
cd /root
B=/root/runs/k25/bin
nvidia-smi --query-gpu=name,power.limit,temperature.gpu --format=csv,noheader
Q="rounds=3 ms=120 warm=40 before=1 after=1"
ME=blas,k25,k25:g2,k25:band8:wave2,k25:g2:band8:wave2
run() {
  local limit=$1 layout=$2 sizes=$3 methods=$4; shift 4
  timeout -k 2 $limit $B/bench run $layout $sizes $methods $Q "$@" 2>&1 | grep -vE "^device|^done|^check .* 0 with errors"
  echo "exit ${PIPESTATUS[0]} ($layout $sizes)"
}
run 50 nn 4096x16384x4096,6144x12288x6144,8192x8192x8192,9216x9216x9216 $ME
run 40 nn 10240x10240x10240,8192x12288x8192 $ME
run 45 nt 4096x16384x7168,4096x7168x129280 $ME
run 40 nn 16384x16384x16384 blas,k25:g2,k25:g2:band8:wave2 rounds=2
echo "large finished"
