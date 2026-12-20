#!/bin/bash
# A short run after the defaults of the plan were fixed (two clusters share a cut tile only with 46 or more k steps
# in a tile, no waves, storing pieces 20 steps shorter): the default beside the setting it replaced.
#   MODAL_PROFILE=fallback uv run modal run cuda/k25/mrun.py --build "bash cuda/k25/build.sh" --gpu "bash cuda/k25/run_confirm.sh; bash cuda/k25/run_san.sh" --tag confirm --gpu-timeout 235
cd /root
B=/root/runs/k25/bin
nvidia-smi --query-gpu=name,power.limit,temperature.gpu --format=csv,noheader
Q="rounds=3 ms=100 warm=40 before=1 after=1"
run() {
  local limit=$1 layout=$2 sizes=$3 methods=$4; shift 4
  timeout -k 2 $limit $B/bench run $layout $sizes $methods $Q "$@" 2>&1 | grep -vE "^device|^done|^check .* 0 with errors"
  echo "exit ${PIPESTATUS[0]} ($layout $sizes)"
}
run 20 nn 4096x4096x4096 blas,k25,k25:g2
echo "== 32 and 40 k steps in a tile: whole tiles (d4, the default) or two clusters share a cut tile (d5)"
run 30 nn 4096x2048x4096,4096x2560x4096 blas,k25,k25:g2,k25:g2:d4,k25:g2:d5
echo "== a size that does not fit in L2: row by row (the default) or the path in waves"
run 20 nn 6144x6144x6144 blas,k25,k25:g2,k25:g2:band8:wave2
echo "== fewer tiles than clusters: the storing piece 20 steps shorter (the default) or 10"
run 20 nn 1024x4096x1024,512x8192x512 blas,k25,k25:head10
echo "confirm finished"
