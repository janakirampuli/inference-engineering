#!/bin/bash
# Fifth run of kernel 26: two warps issue the copies (warp 8 the tiles of A, warp 10 the tiles of B; ci1 is one warp
# as before), and elect.sync in the copy and product loops is the default (bench_l1: only the product loop, bench_l0:
# neither).
#   MODAL_PROFILE=fallback uv run modal run cuda/k26/mrun.py --gpu "bash cuda/k26/run_e.sh" --tag e --gpu-timeout 290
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
  timeout -k 2 15 $B/bench_trace trace $1 $2 $3 2>&1 | grep -E "^trace|rror" | grep -vE "trace launch [1-7]|trace starts|trace ends|mark (15|14| 0|16|10|13|18|23|19| 9):"
  echo "exit ${PIPESTATUS[0]} (trace $1 $2 $3) at $SECONDS s"
}
echo "== first checks"
# one block for a tile, clusters with tiles of 128 and of 256 columns, cut tiles, ragged sizes, both layouts of B
run bench 25 nn 1024x4096x1024,1536x1536x1536,2048x512x2048,300x200x520,1000x1000x1000 lt,k26,k26:ci1,k26:sg0:tc128,k26:sg0 rounds=1 ms=20
[ $RC -ne 0 ] && { echo "the first check failed: stop"; exit 1; }
run bench 25 nt 128x7168x576,4096x7168x256,257x72x264,2000x520x1000 lt,k26,k26:ci1,k26:sg0:tc128,k26:sg0 rounds=1 ms=20
[ $RC -ne 0 ] && { echo "the first check failed: stop"; exit 1; }
run bench 25 nn 4096x1024x4096,3072x3072x3072 lt,k26,k26:ci1 rounds=1 ms=20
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
# ci1: one warp issues all copies. sg0: clusters of two blocks. tc128: tiles of 128 columns
V="k26,k26:ci1,k26:sg0:tc128,k26:sg0:tc128:ci1,k26:sg0"
run bench 50 nn $S1 blas,lt,$V
run bench 50 nn $S2 blas,lt,$V
run bench 45 nt $S3 blas,lt,$V
run bench_l1 30 nn 1536x1536x1536,1024x4096x1024,2560x2560x2560 lt,k26,k26:sg0:tc128 rounds=2
run bench_l0 30 nn 1536x1536x1536,1024x4096x1024,2560x2560x2560 lt,k26,k26:sg0:tc128 rounds=2
echo "run e finished at $SECONDS s"
