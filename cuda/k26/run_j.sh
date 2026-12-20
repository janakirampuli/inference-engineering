#!/bin/bash
# Tenth run of kernel 26: the start of a launch. A block without a cluster now asks for the first 4 steps of its first
# item before anything else (K26_PRIME) and reads one word of each line of its arguments in its first instructions
# (K26_TOUCH). bench has both, bench_p0 no early ask, bench_t0 no early reads, bench_e4 a polled wait before the last
# write-out. The probe measures the first reads of the arguments and the gap between two launches with 4.6 KB of them.
#   MODAL_PROFILE=fallback uv run modal run cuda/k26/mrun.py --build "bash cuda/k26/build.sh" --gpu "bash cuda/k26/run_j.sh" --tag j --gpu-timeout 220
cd /root
B=/root/runs/k26/bin
LIMIT=185
nvidia-smi --query-gpu=name,power.limit,temperature.gpu --format=csv,noheader
Q="rounds=3 ms=30 warm=15 before=1 after=1"
RC=0
run() {
  local bin=$1 limit=$2 layout=$3 sizes=$4 methods=$5; shift 5
  if [ $SECONDS -gt $LIMIT ]; then echo "skipped, out of time ($bin $layout $sizes)"; return; fi
  timeout -k 2 $limit $B/$bin run $layout $sizes $methods $Q "$@" 2>&1 | grep -vE "^device|^done|^csv|^lt .*plan|^check before|^plan"
  RC=${PIPESTATUS[0]}
  echo "exit $RC ($bin $layout $sizes $methods) at $SECONDS s"
}
tr() { # binary layout size method
  if [ $SECONDS -gt $LIMIT ]; then echo "skipped, out of time (trace $*)"; return; fi
  timeout -k 2 15 $B/$1 trace $2 $3 $4 2>&1 | grep -E "^trace|rror" | grep -vE "trace launch [3-7]"
  echo "exit ${PIPESTATUS[0]} ($1 trace $2 $3 $4) at $SECONDS s"
}
stop() { [ $RC -ne 0 ] && { echo "a check failed: stop"; exit 1; }; }
echo "== checks"
# every shape of tile and both ways to issue the copies, on sizes with 1, 2, 4 and many steps and with ragged edges
W="k26,k26:ci1,k26:sg1:tc128,k26:sg1:tc256,k26:sg0:tc128,k26:sg0"
run bench 40 nn 1536x1536x1536,300x200x520,1000x1000x1000,640x64x640,1280x128x1152,768x1088x896,1024x4096x1024,2048x512x2048,2560x2560x2560 $W rounds=1 ms=15
stop
run bench 40 nt 128x7168x576,4096x7168x256,257x72x264,2000x520x1000,1536x1536x1536,900x136x1300,4096x1792x576 $W rounds=1 ms=15
stop
for b in bench_p0 bench_t0 bench_e4; do
  run $b 25 nn 1536x1536x1536,300x200x520,640x64x640,1024x4096x1024,2560x2560x2560 k26,k26:ci1,k26:sg1:tc256,k26:sg0 rounds=1 ms=15
  stop
  run $b 25 nt 128x7168x576,257x72x264,4096x7168x256 k26,k26:sg1:tc256,k26:sg0 rounds=1 ms=15
  stop
done
echo "== probe"
timeout -k 2 40 $B/probe ij 2>&1 | grep -vE "^device"
echo "exit $? (probe ij) at $SECONDS s"
echo "== a few marks outside the loops, with and without the early ask"
for s in 1536x1536x1536 1024x1024x1024 1536x256x1536 2048x2048x2048; do
  tr bench_trace nn $s k26
  tr bench_trace_p0 nn $s k26
done
tr bench_trace nt 4096x7168x256 k26
tr bench_trace nn 2560x2560x2560 k26:sg1:tc128
echo "== all marks"
tr bench_tracef nn 1536x1536x1536 k26
tr bench_tracef nn 4096x4096x4096 k26
echo "== times: the early ask, the early reads and the polled wait"
S="1536x1536x1536,1024x1024x1024,1536x256x1536,1024x4096x1024,2048x2048x2048"
for b in bench bench_p0 bench_t0 bench_e4 bench; do
  run $b 30 nn $S lt,k26
done
for b in bench bench_p0 bench_t0; do
  run $b 30 nt 4096x7168x256,128x7168x576,4096x1792x256 lt,k26
done
echo "== times: the shapes of the tiles"
run bench 40 nn 2560x512x2560,2560x2560x2560,3072x3072x3072,2048x2048x2048 lt,k26,k26:sg1:tc128,k26:sg1:tc256,k26:sg0:tc128,k26:sg0
run bench 40 nt 4096x7168x576,4096x1792x576 lt,k26,k26:sg1:tc128,k26:sg0:tc128,k26:sg0
run bench 30 nn 4096x4096x4096 lt,k26
run bench_t0 30 nn 4096x4096x4096,2560x2560x2560 lt,k26
echo "run j finished at $SECONDS s"
