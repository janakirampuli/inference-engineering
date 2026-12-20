#!/bin/bash
# Third tuning run, part a: the row by row dealing (d4 whole tiles, d5 with pairs of clusters that share a cut tile)
# beside the dealing along the path (d1, d2), with and without the two lists of clusters (g2).
# At 4096 cubed the new default should be as fast as kernel 24's plan run by kernel 25 (p24) and as kernel 24.
#   MODAL_PROFILE=fallback uv run modal run cuda/k25/mrun.py --build "bash cuda/k25/build.sh" --gpu "bash cuda/k25/run_tune3a.sh" --tag tune3a --gpu-timeout 235
cd /root
B=/root/runs/k25/bin
nvidia-smi --query-gpu=name,power.limit,temperature.gpu --format=csv,noheader
Q="rounds=3 ms=100 warm=40 before=1 after=1"
run() {
  local limit=$1 layout=$2 sizes=$3 methods=$4; shift 4
  timeout -k 2 $limit $B/bench run $layout $sizes $methods $Q "$@" 2>&1 | grep -vE "^device|^done|^check .* 0 with errors"
  echo "exit ${PIPESTATUS[0]} ($layout $sizes)"
}
echo "== 4096 cubed"
run 40 nn 4096x4096x4096 blas,k24,k25,k25:d2,k25:d4,k25:g2,k25:g2:p24,k25:g2:d2,k25:g2:d4,k25:g2:tr1 rounds=5 ms=150
echo "== sizes that do not fit in L2: waves along the path, or row by row without waves"
run 60 nn 6144x6144x6144,8192x8192x8192,4096x8192x4096,8192x4096x8192 blas,k25,k25:g2,k25:wave0,k25:g2:wave0,k25:g2:wave0:d4,k25:g2:wave1
echo "== sizes that fit in L2"
M=blas,k22,k25:d1,k25:d4,k25:d5,k25:g2:d1,k25:g2:d4,k25:g2:d5
run 50 nn 3072x3072x3072,4096x1024x4096,4096x2048x4096,4096x3072x4096 $M
run 50 nn 4000x4096x4104,4096x7168x2112,5000x3000x6000 $M,k25:g2:d5:tr1
run 50 nn 8192x2048x4096,4096x2048x8192,2048x1024x8192 $M,k25:g2:d5:tr0
echo "tune3a finished"
