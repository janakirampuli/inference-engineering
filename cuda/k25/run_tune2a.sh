#!/bin/bash
# Second tuning run, part a: what the two lists of clusters (one for each half of the L2 cache, option g2) are worth,
# and which bands and waves suit them at sizes that do not fit in L2.
# At 4096 cubed kernel 25 also runs the plan of kernel 24 (p24): with the same plan, only the code of the kernels differs.
#   MODAL_PROFILE=fallback uv run modal run cuda/k25/mrun.py --build "bash cuda/k25/build.sh" --gpu "bash cuda/k25/run_tune2a.sh" --tag tune2a --gpu-timeout 235
cd /root
B=/root/runs/k25/bin
nvidia-smi --query-gpu=name,power.limit,temperature.gpu --format=csv,noheader
Q="rounds=3 ms=120 warm=40 before=1 after=1"
run() {
  local limit=$1 layout=$2 sizes=$3 methods=$4; shift 4
  timeout -k 2 $limit $B/bench run $layout $sizes $methods $Q "$@" 2>&1 | grep -vE "^device|^done|^check .* 0 with errors"
  echo "exit ${PIPESTATUS[0]} ($layout $sizes)"
}
echo "== 4096 cubed"
run 45 nn 4096x4096x4096 blas,k24,k25,k25:d1,k25:g2,k25:g2:d1,k25:g2:p24,k25:g2:rm1,k25:g2:rm2,k25:g2:tr1 rounds=5 ms=150
BIG=blas,k25,k25:wave1,k25:g2,k25:g2:wave1,k25:g2:band6:wave1,k25:g2:band10:wave1,k25:g2:band4:wave1,k25:g2:band12:wave2,k25:g2:band16:wave1,k25:g2:tr1,k25:g2:tr1:wave1,k25:g2:d2
echo "== sizes that do not fit in L2"
run 55 nn 6144x6144x6144,8192x8192x8192 $BIG
run 55 nn 4096x8192x4096,8192x4096x8192 $BIG
echo "tune2a finished"
