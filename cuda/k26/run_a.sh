#!/bin/bash
# First run of kernel 26: the probe's parts 4 and 5, where the cycles of a launch go, and checked times of a few sizes.
#   MODAL_PROFILE=fallback uv run modal run cuda/k26/mrun.py --build "bash cuda/k26/build.sh" --gpu "bash cuda/k26/run_a.sh" --tag a --gpu-timeout 280
cd /root
B=/root/runs/k26/bin
nvidia-smi --query-gpu=name,power.limit,temperature.gpu --format=csv,noheader
timeout -k 2 60 $B/probe 45 2>&1
echo "exit $? (probe)"
echo "== where the cycles go"
tr() {
  timeout -k 2 20 $B/bench_trace trace $1 $2 $3 2>&1 | grep -E "^trace|^plan|rror"
  echo "exit ${PIPESTATUS[0]} (trace $1 $2 $3)"
}
tr nn 2048x512x2048 k26
tr nn 256x4096x256 k26
tr nn 1024x4096x1024 k26
tr nt 128x2048x7168 k26
tr nn 128x7168x4096 k26
echo "== checks and times"
Q="rounds=3 ms=60 warm=20 before=2 after=2"
run() {
  local limit=$1 layout=$2 sizes=$3 methods=$4; shift 4
  timeout -k 2 $limit $B/bench run $layout $sizes $methods $Q "$@" 2>&1 | grep -vE "^device|^done|^csv"
  echo "exit ${PIPESTATUS[0]} ($layout $sizes)"
}
run 70 nn 2048x512x2048,256x4096x256,1024x4096x1024,1024x256x1896,128x2048x7168,128x7168x4096,100x512x104,129x64x1032,257x72x264,8x8x8 blas,lt,k25,k26
run 60 nt 128x2048x7168,128x7168x2112,128x512x32768,128x7168x576,300x200x520,4096x7168x576 blas,lt,k25,k26
run 40 nn 4096x4096x4096 blas,lt,k25:g2,k26:g2
echo "run a finished"
