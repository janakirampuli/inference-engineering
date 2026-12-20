#!/bin/bash
# Third run of kernel 26: the start with one relaxed barrier, the short way to the first store, and the fences for
# global memory at the flags. Traces, then checked times of the four tile shapes on short and long sizes.
#   MODAL_PROFILE=fallback uv run modal run cuda/k26/mrun.py --gpu "bash cuda/k26/run_c.sh" --tag c --gpu-timeout 290
cd /root
B=/root/runs/k26/bin
LIMIT=255 # seconds of the whole script: steps that would start later are skipped
nvidia-smi --query-gpu=name,power.limit,temperature.gpu --format=csv,noheader
Q="rounds=3 ms=50 warm=20 before=2 after=2"
RC=0
run() {
  local limit=$1 layout=$2 sizes=$3 methods=$4; shift 4
  if [ $SECONDS -gt $LIMIT ]; then echo "skipped, out of time ($layout $sizes)"; return; fi
  timeout -k 2 $limit $B/bench run $layout $sizes $methods $Q "$@" 2>&1 | grep -vE "^device|^done|^csv|^lt .*plan"
  RC=${PIPESTATUS[0]}
  echo "exit $RC ($layout $sizes $methods) at $SECONDS s"
}
tr() {
  if [ $SECONDS -gt $LIMIT ]; then echo "skipped, out of time (trace $*)"; return; fi
  timeout -k 2 15 $B/bench_trace trace $1 $2 $3 2>&1 | grep -E "^trace|^plan|rror"
  echo "exit ${PIPESTATUS[0]} (trace $1 $2 $3) at $SECONDS s"
}
# A launch that hangs would cost its whole time limit at every later step, so the script ends here if one of the
# kinds of start or of write-out does not pass its check: a cluster with one item, a single block, a cluster with
# more items, and cut tiles in both kinds of block
echo "== first checks"
run 20 nn 2048x512x2048 k26 rounds=1
[ $RC -ne 0 ] && { echo "the first check failed: stop"; exit 1; }
run 20 nn 128x2048x7168 k26 rounds=1
[ $RC -ne 0 ] && { echo "the first check failed: stop"; exit 1; }
run 25 nn 4096x1024x4096 k26 rounds=1
[ $RC -ne 0 ] && { echo "the first check failed: stop"; exit 1; }
run 20 nn 256x4096x256 k26,k26:sg1:tc128,k26:zf0 rounds=1
[ $RC -ne 0 ] && { echo "the first check failed: stop"; exit 1; }
echo "== where the cycles go"
tr nn 2048x512x2048 k26
tr nn 2048x512x2048 k26:sg1
tr nn 2048x512x2048 k26:sg1:tc128
tr nn 1024x256x1896 k26
tr nn 1024x256x1896 k26:sg1:tc128
tr nn 256x4096x256 k26
tr nn 256x4096x256 k26:sg1:tc128
tr nn 256x4096x256 k26:zm16
tr nn 1024x4096x1024 k26
tr nn 1024x4096x1024 k26:sg1
tr nt 128x2048x7168 k26
tr nt 128x2048x7168 k26:tc128
tr nn 128x7168x4096 k26
tr nn 4096x4096x4096 k26:g2
echo "== checks and times"
G4="k26,k26:sg1,k26:tc128,k26:sg1:tc128"
run 60 nn 2048x512x2048,1024x256x1896,256x4096x256,1024x4096x1024 blas,lt,k25,$G4
run 60 nn 512x1024x512,512x512x2048,2048x2048x2048,1024x1024x4096 blas,lt,k25,$G4
run 60 nn 4096x512x4096,2048x256x8192,300x200x520,257x72x264,129x64x1032 blas,lt,k25,$G4
run 60 nn 128x2048x7168,128x7168x4096,100x512x104,64x4096x4096,8x8x8 blas,lt,k25,k26,k26:tc128
run 60 nt 128x2048x7168,128x7168x2112,128x512x32768,128x7168x576,300x200x520 blas,lt,k25,k26,k26:tc128
run 40 nt 4096x7168x576 blas,lt,k25,$G4
run 40 nn 4096x4096x4096 blas,lt,k25:g2,k26:g2
run 40 nt 4096x7168x2112 blas,lt,k25,k26
# the flags of cut tiles with the old fence for all of memory, and without fences: what the fences cost
run 40 nn 256x4096x256,128x2048x7168 k26,k26:zm16,k26:zm3
echo "run c finished at $SECONDS s"
