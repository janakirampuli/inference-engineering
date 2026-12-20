#!/bin/bash
# Fourth run of kernel 26: what limits a step. The probe measures the copies to shared memory by how many are on
# their way, and the products by the width of the tile. The traces say how long the copy thread waits for room and
# the product thread for tiles. Then times of steps of two units for tiles of 128 columns (default; su3 is the old
# ring) and of the loops with elect.sync (bench_lean).
#   MODAL_PROFILE=fallback uv run modal run cuda/k26/mrun.py --gpu "bash cuda/k26/run_d.sh" --tag d --gpu-timeout 290
cd /root
B=/root/runs/k26/bin
LIMIT=255 # seconds of the whole script: steps that would start later are skipped
nvidia-smi --query-gpu=name,power.limit,temperature.gpu --format=csv,noheader
Q="rounds=3 ms=40 warm=20 before=1 after=1"
RC=0
run() {
  local bin=$1 limit=$2 layout=$3 sizes=$4 methods=$5; shift 5
  if [ $SECONDS -gt $LIMIT ]; then echo "skipped, out of time ($layout $sizes)"; return; fi
  timeout -k 2 $limit $B/$bin run $layout $sizes $methods $Q "$@" 2>&1 | grep -vE "^device|^done|^csv|^lt .*plan|^check before"
  RC=${PIPESTATUS[0]}
  echo "exit $RC ($bin $layout $sizes $methods) at $SECONDS s"
}
tr() {
  if [ $SECONDS -gt $LIMIT ]; then echo "skipped, out of time (trace $*)"; return; fi
  timeout -k 2 15 $B/bench_trace trace $1 $2 $3 2>&1 | grep -E "^trace|^plan|rror" | grep -vE "trace launch [1-7]|trace starts|trace ends"
  echo "exit ${PIPESTATUS[0]} (trace $1 $2 $3) at $SECONDS s"
}
echo "== first checks"
run bench 20 nn 1024x4096x1024 k26,k26:su3 rounds=1
[ $RC -ne 0 ] && { echo "the first check failed: stop"; exit 1; }
run bench_lean 20 nn 1024x4096x1024,2048x512x2048 k26,k26:sg0 rounds=1
[ $RC -ne 0 ] && { echo "the first check of bench_lean failed: stop"; exit 1; }
run bench_lean 25 nn 4096x1024x4096 k26 rounds=1
[ $RC -ne 0 ] && { echo "the first check of bench_lean failed: stop"; exit 1; }
echo "== probe"
timeout -k 2 40 $B/probe 89 2>&1 | grep -v "^device"
echo "exit ${PIPESTATUS[0]} (probe 89) at $SECONDS s"
echo "== where the cycles go"
tr nn 1024x4096x1024 k26
tr nn 1024x4096x1024 k26:su3
tr nn 1024x4096x1024 k26:sg1:tc256
tr nn 1024x4096x1024 k26:sg0
tr nn 1024x4096x1024 k26:sg0:tc128
tr nn 1536x1536x1536 k26
tr nn 2048x2048x2048 k26
tr nn 2560x2560x2560 k26
tr nt 4096x7168x576 k26
tr nn 4096x4096x4096 k26:g2
echo "== times"
S1="1024x4096x1024,1024x1024x1024,1536x1536x1536,512x8192x512"
S2="2048x2048x2048,2560x2560x2560,4096x4096x4096"
# sg0: clusters of two blocks. tc128: tiles of 128 columns
V="k26,k26:su3,k26:sg0,k26:sg0:tc128"
run bench 50 nn $S1 blas,lt,$V
run bench_lean 45 nn $S1 lt,$V
run bench 50 nn $S2 blas,lt,k26,k26:sg0,k26:sg0:tc128
run bench_lean 45 nn $S2 lt,k26,k26:sg0,k26:sg0:tc128
run bench 45 nt 4096x7168x576,4096x7168x256,128x7168x576 blas,lt,$V
run bench_lean 40 nt 4096x7168x576,4096x7168x256,128x7168x576 lt,$V
echo "run d finished at $SECONDS s"
