#!/bin/bash
# The sweep behind the chart: kernel 25 beside cublasGemmEx, cublasLtMatmul and kernel 22 over many sizes.
# Every method is checked against an FP64 product over all of C before and after its timing.
# k25 is kernel 25 with its defaults. k25:g2 also uses the two lists of clusters from the probe of the L2 cache.
# The sizes are split over four runs, so that each one fits in a GPU call of at most 235 seconds:
#   MODAL_PROFILE=fallback uv run modal run cuda/k25/mrun.py --gpu "bash cuda/k25/run_sweep.sh 1" --tag sweep1 --gpu-timeout 235
#   (then 2, 3 and 4)
# A sample is the launches of 120 ms in a row, after 40 ms of the same method. In each of the 4 rounds every method
# of a size is sampled once, in a random order.
# Above 320 MiB of A and B the planner deals the tiles along the path in waves. On those sizes two more methods
# run for comparison: the tiles dealt row by row (fit100000), and the bands of the path in the other direction
# (tr0 or tr1, whichever the planner does not choose).
cd /root
B=/root/runs/k25/bin
nvidia-smi --query-gpu=name,power.limit,temperature.gpu --format=csv,noheader
Q="rounds=4 ms=120 warm=40 before=1 after=1"
NN=blas,lt,k22,k25,k25:g2
NT=blas,lt,k25,k25:g2
ROWS=k25:g2:fit100000
run() {
  local limit=$1 layout=$2 sizes=$3 methods=$4; shift 4
  timeout -k 2 $limit $B/bench run $layout $sizes $methods $Q "$@" 2>&1 | grep -vE "^device|^done|^check .* 0 with errors"
  echo "exit ${PIPESTATUS[0]} ($layout $sizes)"
}
case "$1" in
1)
  echo "== cubes"
  run 50 nn 1024x1024x1024,1536x1536x1536,2048x2048x2048,2560x2560x2560,3072x3072x3072,4096x4096x4096,5120x5120x5120 $NN
  run 40 nn 6144x6144x6144,7168x7168x7168,8192x8192x8192 $NN
  echo "== 4096 x K x 4096"
  run 90 nn 4096x64x4096,4096x128x4096,4096x256x4096,4096x512x4096,4096x768x4096,4096x1024x4096,4096x1536x4096,4096x2048x4096,4096x2560x4096,4096x3072x4096,4096x6144x4096,4096x8192x4096 $NN
  ;;
2)
  echo "== other shapes"
  run 60 nn 256x4096x256,512x8192x512,1024x256x1896,1000x512x1896,1001x1008x1000,2048x512x2048,1024x4096x1024,2048x4096x2048,1024x8192x1024 $NN
  run 60 nn 4096x4096x136,2048x1024x8192,5000x3000x6000,8192x1024x2048,8192x2048x4096,4096x2048x8192,4000x4096x4104,16384x512x1024,1024x512x16384 $NN
  run 40 nn 8192x1024x8192,16384x1024x16384 $NN
  ;;
3)
  echo "== the sizes of a linear layer: B is N x K, as DeepGEMM tests them"
  run 70 nt 4096x7168x576,4096x7168x2112,4096x1536x24576,4096x512x32768,4096x7168x4096,4096x2048x7168 $NT
  run 70 nt 4096x16384x7168,4096x7168x129280,128x7168x129280 $NT,$ROWS,k25:g2:tr1
  run 60 nt 128x7168x576,128x7168x2112,128x1536x24576,128x512x32768,128x16384x7168,128x7168x4096,128x2048x7168 $NT
  echo "== N is a multiple of 4 and not of 8"
  run 30 nt 5000x3000x6004,4096x4096x4100,1000x1024x2052 $NT
  ;;
4)
  echo "== A and B far larger than the L2 cache"
  run 50 nn 10240x10240x10240,12288x12288x12288 $NN,$ROWS
  run 80 nn 16384x16384x16384 $NN,$ROWS
  run 30 nn 2048x16384x16384 $NN,$ROWS,k25:g2:tr1
  run 30 nn 16384x16384x2048 $NN,$ROWS,k25:g2:tr0
  ;;
*) echo "give 1, 2, 3 or 4"; exit 1 ;;
esac
echo "sweep $1 finished"
