#!/bin/bash
# Sixth run of kernel 26: waits for a barrier that let their threads sleep (option sl<bits>: 1 warps 0 to 7, 2 the
# product warp, 4 the copy warps; sn<ns> the longest sleep), and two parts of the probe: the cost of single
# instructions of the copy loop beside warps that wait in a loop or asleep (c), and plain stores of a tile (b).
#   MODAL_PROFILE=fallback uv run modal run cuda/k26/mrun.py --gpu "bash cuda/k26/run_f.sh" --tag f --gpu-timeout 290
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
  timeout -k 2 15 $B/bench_trace trace $1 $2 $3 2>&1 | grep -E "^trace|rror" | grep -vE "trace launch [1-7]|trace starts|trace ends|mark (15|14| 0|16|10|13|18|23|19| 9|21):"
  echo "exit ${PIPESTATUS[0]} (trace $1 $2 $3) at $SECONDS s"
}
echo "== first checks"
W="lt,k26,k26:sl1,k26:sl7,k26:sg0:tc128:sl7,k26:sg0:sl7"
run bench 25 nn 1024x4096x1024,1536x1536x1536,2048x512x2048,300x200x520,1000x1000x1000 $W rounds=1 ms=20
[ $RC -ne 0 ] && { echo "the first check failed: stop"; exit 1; }
run bench 25 nt 128x7168x576,4096x7168x256,257x72x264,2000x520x1000 $W rounds=1 ms=20
[ $RC -ne 0 ] && { echo "the first check failed: stop"; exit 1; }
run bench 25 nn 4096x1024x4096,3072x3072x3072 lt,k26,k26:sl7 rounds=1 ms=20
[ $RC -ne 0 ] && { echo "the first check failed: stop"; exit 1; }
echo "== probe"
timeout -k 2 60 $B/probe cb 2>&1 | grep -v "^device"
echo "exit ${PIPESTATUS[0]} (probe cb) at $SECONDS s"
echo "== where the cycles go"
tr nn 1536x1536x1536 k26
tr nn 1536x1536x1536 k26:sl1
tr nn 1536x1536x1536 k26:sl3
tr nn 1536x1536x1536 k26:sl7
tr nn 1536x1536x1536 k26:sg0:tc128:sl7
tr nn 1024x4096x1024 k26:sl7
tr nn 2048x2048x2048 k26:sl7
tr nn 2560x2560x2560 k26:sg0:tc128:sl7
tr nt 4096x7168x576 k26:sg0:tc128:sl7
tr nn 4096x4096x4096 k26:g2:sl7
echo "== times"
S1="1024x4096x1024,1024x1024x1024,1536x1536x1536,512x8192x512"
S2="2048x2048x2048,2560x2560x2560,4096x4096x4096"
S3="4096x7168x576,4096x7168x256,128x7168x576"
V="k26,k26:sl1,k26:sl3,k26:sl5,k26:sl7,k26:sl7:sn500,k26:sg0:tc128,k26:sg0:tc128:sl7"
run bench 60 nn $S1 blas,lt,$V
run bench 60 nn $S2 blas,lt,$V
run bench 55 nt $S3 blas,lt,$V
run bench_l1 30 nn 1536x1536x1536,1024x4096x1024,2560x2560x2560 lt,k26,k26:sl7,k26:sg0:tc128:sl7 rounds=2
echo "run f finished at $SECONDS s"
