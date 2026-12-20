#!/bin/bash
# Seventh run of kernel 26: a copy warp asks for two steps of 128 columns in a turn of its loop, and the waits of
# every step test their barrier with mbarrier.test_wait (bench_b1: one step in a turn, bench_p0: mbarrier.try_wait).
#   MODAL_PROFILE=fallback uv run modal run cuda/k26/mrun.py --gpu "bash cuda/k26/run_g.sh" --tag g --gpu-timeout 290
cd /root
B=/root/runs/k26/bin
LIMIT=250 # seconds of the whole script: steps that would start later are skipped
nvidia-smi --query-gpu=name,power.limit,temperature.gpu --format=csv,noheader
Q="rounds=3 ms=40 warm=20 before=1 after=1"
RC=0
run() {
  local bin=$1 limit=$2 layout=$3 sizes=$4 methods=$5; shift 5
  if [ $SECONDS -gt $LIMIT ]; then echo "skipped, out of time ($layout $sizes)"; return; fi
  timeout -k 2 $limit $B/$bin run $layout $sizes $methods $Q "$@" 2>&1 | grep -vE "^device|^done|^csv|^lt .*plan|^check before|^plan"
  RC=${PIPESTATUS[0]}
  echo "exit $RC ($bin $layout $sizes $methods) at $SECONDS s"
}
tr() {
  if [ $SECONDS -gt $LIMIT ]; then echo "skipped, out of time (trace $*)"; return; fi
  timeout -k 2 15 $B/bench_trace trace $1 $2 $3 2>&1 | grep -E "^trace|rror" | grep -vE "trace launch [1-7]|trace starts|trace ends|mark (10|13|19| 9|21):"
  echo "exit ${PIPESTATUS[0]} (trace $1 $2 $3) at $SECONDS s"
}
echo "== first checks"
# one block for a tile, clusters with tiles of 128 and of 256 columns, cut tiles, ragged sizes, odd and even counts
# of steps, both layouts of B
W="lt,k26,k26:ci1,k26:sg0:tc128,k26:sg0"
run bench 30 nn 1024x4096x1024,1536x1536x1536,2048x512x2048,300x200x520,1000x1000x1000,640x64x640,1280x448x1152,768x1088x896 $W rounds=1 ms=20
[ $RC -ne 0 ] && { echo "the first check failed: stop"; exit 1; }
run bench 30 nt 128x7168x576,4096x7168x256,257x72x264,2000x520x1000,1536x1536x1536,900x136x1300 $W rounds=1 ms=20
[ $RC -ne 0 ] && { echo "the first check failed: stop"; exit 1; }
run bench 25 nn 4096x1024x4096,3072x3072x3072,2560x2560x2560 lt,k26,k26:sg0:tc128 rounds=1 ms=20
[ $RC -ne 0 ] && { echo "the first check failed: stop"; exit 1; }
echo "== where the cycles go"
tr nn 1536x1536x1536 k26
tr nn 1536x1536x1536 k26:ci1
tr nn 1536x1536x1536 k26:sg0:tc128
tr nn 1024x4096x1024 k26
tr nn 1024x4096x1024 k26:sg0:tc128
tr nn 2048x2048x2048 k26
tr nn 2560x2560x2560 k26:sg0:tc128
tr nt 4096x7168x576 k26:sg0:tc128
tr nt 4096x7168x256 k26
tr nn 4096x4096x4096 k26:g2
echo "== times"
S1="1024x4096x1024,1024x1024x1024,1536x1536x1536,512x8192x512"
S2="2048x2048x2048,2560x2560x2560,4096x4096x4096"
S3="4096x7168x576,4096x7168x256,128x7168x576"
V="k26,k26:ci1,k26:sg0:tc128,k26:sg0:tc128:ci1,k26:sg0"
run bench 50 nn $S1 blas,lt,$V
run bench 50 nn $S2 blas,lt,$V
run bench 45 nt $S3 blas,lt,$V
# the same kernel with one of the two changes left out, and with both left out (the kernel of the round before)
X="1536x1536x1536,1024x4096x1024,2560x2560x2560,2048x2048x2048,4096x4096x4096"
for b in bench bench_b1 bench_p0 bench_b1p0; do
  run $b 30 nn $X lt,k26,k26:sg0:tc128,k26:sg0 rounds=2
  run $b 20 nt 4096x7168x576,4096x7168x256 lt,k26,k26:sg0:tc128,k26:sg0 rounds=2
done
echo "run g finished at $SECONDS s"
