#!/bin/bash
# Ninth run of kernel 26: where the fixed cycles of a launch go. The probe measures what a mark of the trace costs,
# the first instructions of a block, and products with M = 64. bench_trace keeps a few marks outside the loops of
# the steps, bench_tracef keeps all of them.
#   MODAL_PROFILE=fallback uv run modal run cuda/k26/mrun.py --gpu "bash cuda/k26/run_i.sh" --tag i --gpu-timeout 200
cd /root
B=/root/runs/k26/bin
LIMIT=170
nvidia-smi --query-gpu=name,power.limit,temperature.gpu --format=csv,noheader
Q="rounds=3 ms=30 warm=15 before=1 after=1"
RC=0
run() {
  local bin=$1 limit=$2 layout=$3 sizes=$4 methods=$5; shift 5
  if [ $SECONDS -gt $LIMIT ]; then echo "skipped, out of time ($layout $sizes)"; return; fi
  timeout -k 2 $limit $B/$bin run $layout $sizes $methods $Q "$@" 2>&1 | grep -vE "^device|^done|^csv|^lt .*plan|^check before|^plan"
  RC=${PIPESTATUS[0]}
  echo "exit $RC ($bin $layout $sizes $methods) at $SECONDS s"
}
tr() { # binary layout size method
  if [ $SECONDS -gt $LIMIT ]; then echo "skipped, out of time (trace $*)"; return; fi
  timeout -k 2 15 $B/$1 trace $2 $3 $4 2>&1 | grep -E "^trace|rror" | grep -vE "trace launch [4-7]"
  echo "exit ${PIPESTATUS[0]} ($1 trace $2 $3 $4) at $SECONDS s"
}
echo "== first checks"
W="lt,k26,k26:sg0:tc128,k26:sg0"
run bench 30 nn 1024x4096x1024,1536x1536x1536,300x200x520,1000x1000x1000,640x64x640,2560x2560x2560 $W rounds=1 ms=20
[ $RC -ne 0 ] && { echo "the first check failed: stop"; exit 1; }
run bench 30 nt 128x7168x576,4096x7168x256,257x72x264,2000x520x1000 $W rounds=1 ms=20
[ $RC -ne 0 ] && { echo "the first check failed: stop"; exit 1; }
echo "== probe"
timeout -k 2 40 $B/probe fgh 2>&1 | grep -vE "^device"
echo "exit $? (probe fgh) at $SECONDS s"
echo "== a few marks outside the loops"
tr bench_trace nn 1536x1536x1536 k26
tr bench_trace nn 1536x1536x1536 k26:sg0:tc128
tr bench_trace nn 1024x1024x1024 k26
tr bench_trace nn 1536x256x1536 k26
tr bench_trace nn 1024x4096x1024 k26
tr bench_trace nn 2048x2048x2048 k26
tr bench_trace nn 2560x2560x2560 k26:sg0:tc128
tr bench_trace nt 4096x7168x576 k26
tr bench_trace nt 4096x7168x576 k26:sg0:tc128
tr bench_trace nt 4096x7168x256 k26
tr bench_trace nn 4096x4096x4096 k26
echo "== all marks"
tr bench_tracef nn 1536x1536x1536 k26
tr bench_tracef nn 1536x1536x1536 k26:sg0:tc128
tr bench_tracef nn 1024x1024x1024 k26
echo "== times"
run bench 40 nn 1024x1024x1024,1536x1536x1536,1024x4096x1024,2048x2048x2048 lt,k26,k26:sg0:tc128
echo "run i finished at $SECONDS s"
