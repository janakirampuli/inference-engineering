#!/bin/bash
# Second part of the fourth run: the copies from more than one warp and with elect.sync (probe a), and where the
# cycles of a step go in the build with the elect.sync loops (bench_trace_lean).
#   MODAL_PROFILE=fallback uv run modal run cuda/k26/mrun.py --gpu "bash cuda/k26/run_d2.sh; bash cuda/k26/run_san.sh" --tag d2 --gpu-timeout 290
cd /root
B=/root/runs/k26/bin
nvidia-smi --query-gpu=name,power.limit,temperature.gpu --format=csv,noheader
Q="rounds=1 ms=30 warm=10 before=1 after=1"
RC=0
run() {
  local bin=$1 limit=$2 layout=$3 sizes=$4 methods=$5; shift 5
  timeout -k 2 $limit $B/$bin run $layout $sizes $methods $Q "$@" 2>&1 | grep -vE "^device|^done|^csv|^lt .*plan|^check before|^plan"
  RC=${PIPESTATUS[0]}
  echo "exit $RC ($bin $layout $sizes $methods) at $SECONDS s"
}
tr() {
  local bin=$1; shift
  timeout -k 2 15 $B/$bin trace $1 $2 $3 2>&1 | grep -E "^trace|rror" | grep -vE "trace launch [1-7]|trace starts|trace ends|mark (15|14| 0|16|10|13|18|23|19| 9):"
  echo "exit ${PIPESTATUS[0]} ($bin $1 $2 $3) at $SECONDS s"
}
echo "== first checks"
run bench 20 nn 1024x4096x1024,1536x1536x1536,2048x512x2048,300x200x520 lt,k26
[ $RC -ne 0 ] && { echo "the first check failed: stop"; exit 1; }
run bench_lean 20 nn 1024x4096x1024,1536x1536x1536,2048x512x2048,300x200x520 lt,k26
[ $RC -ne 0 ] && { echo "the first check of bench_lean failed: stop"; exit 1; }
run bench_lean 20 nt 128x7168x576,4096x7168x256,257x72x264 lt,k26
echo "== probe"
timeout -k 2 40 $B/probe a 2>&1 | grep -v "^device"
echo "exit ${PIPESTATUS[0]} (probe a) at $SECONDS s"
echo "== where the cycles go"
tr bench_trace nn 1536x1536x1536 k26
tr bench_trace_lean nn 1536x1536x1536 k26
tr bench_trace_lean nn 1536x1536x1536 k26:sg0:tc128
tr bench_trace_lean nn 1024x4096x1024 k26
tr bench_trace_lean nn 1024x4096x1024 k26:sg0:tc128
tr bench_trace_lean nn 2048x2048x2048 k26
tr bench_trace_lean nn 2048x2048x2048 k26:sg0
tr bench_trace_lean nn 2560x2560x2560 k26:sg0:tc128
tr bench_trace_lean nt 4096x7168x576 k26
tr bench_trace_lean nt 4096x7168x256 k26
echo "run d2 finished at $SECONDS s"
