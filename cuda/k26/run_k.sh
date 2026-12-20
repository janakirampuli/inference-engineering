#!/bin/bash
# Eleventh run of kernel 26: the early ask on the kernel of round I. A block without a cluster asks for the first steps
# of its first item before its copy warps set up their loop (K26_PRIME), at a place that K26_EARLY_AT names.
# bench_p0 is the kernel of round I and the control of this run. The binaries to time come as arguments, so that only
# the variants whose machine code kept the short loops of the steps are run:
#   MODAL_PROFILE=fallback uv run modal run cuda/k26/mrun.py --gpu "bash cuda/k26/run_k.sh bench bench_a2" --tag k --gpu-timeout 220
cd /root
B=/root/runs/k26/bin
LIMIT=185
BINS="${*:-bench}"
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
for b in $BINS; do
  run $b 40 nn 1536x1536x1536,300x200x520,1000x1000x1000,640x64x640,1280x128x1152,768x1088x896,1024x4096x1024,2048x512x2048,2560x2560x2560,128x64x128,200x192x8 $W rounds=1 ms=15
  stop
  run $b 40 nt 128x7168x576,4096x7168x256,257x72x264,2000x520x1000,1536x1536x1536,900x136x1300,4096x1792x576,64x128x260 $W rounds=1 ms=15
  stop
done
run bench_p0 25 nn 1536x1536x1536,300x200x520,640x64x640,1024x4096x1024,2560x2560x2560 k26,k26:ci1,k26:sg1:tc256,k26:sg0 rounds=1 ms=15
stop
echo "== a few marks outside the loops: the control, then each binary with the early ask"
for s in 1536x1536x1536 1024x1024x1024 1536x256x1536 2048x2048x2048; do
  tr bench_trace_p0 nn $s k26
  for b in $BINS; do tr ${b/bench/bench_trace} nn $s k26; done
done
for b in $BINS; do tr ${b/bench/bench_trace} nt 4096x7168x256 k26; done
echo "== times, single blocks"
S="1536x1536x1536,1024x1024x1024,1536x256x1536,1024x4096x1024,2048x2048x2048,640x64x640,300x200x520"
T="4096x7168x256,128x7168x576,4096x1792x256"
for b in bench_p0 $BINS bench_p0 $BINS; do
  run $b 30 nn $S lt,k26
done
for b in bench_p0 $BINS bench_p0; do
  run $b 30 nt $T lt,k26
done
echo "== times, clusters: the early ask is not in this kernel"
for b in bench_p0 $BINS; do
  run $b 30 nn 4096x4096x4096,2560x2560x2560,3072x3072x3072 lt,k26
done
echo "run k finished at $SECONDS s"
