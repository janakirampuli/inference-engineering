#!/bin/bash
# Eighth run of kernel 26: the time of a launch against K at fixed M and N, for cuBLAS and for kernel 26. The slope is
# the time of a step of K = 64 and the rest is the time of the start and the end, measured on the builds without
# marks. Uses the binaries of build g (bench_b1p0: one step in a turn and mbarrier.try_wait, bench: two and test_wait).
#   MODAL_PROFILE=fallback uv run modal run cuda/k26/mrun.py --gpu "bash cuda/k26/run_h.sh" --tag h --gpu-timeout 200
cd /root
B=/root/runs/k26/bin
LIMIT=170
nvidia-smi --query-gpu=name,power.limit,temperature.gpu --format=csv,noheader
Q="rounds=3 ms=30 warm=15 before=0 after=1"
run() {
  local bin=$1 limit=$2 layout=$3 sizes=$4 methods=$5; shift 5
  if [ $SECONDS -gt $LIMIT ]; then echo "skipped, out of time ($layout $sizes)"; return; fi
  timeout -k 2 $limit $B/$bin run $layout $sizes $methods $Q "$@" 2>&1 | grep -vE "^device|^done|^csv|^lt .*plan|^check before|^plan"
  echo "exit ${PIPESTATUS[0]} ($bin $layout $sizes $methods) at $SECONDS s"
}
sweep() { # M N layout methods, then the values of K
  local m=$1 n=$2 layout=$3 methods=$4; shift 4
  local s=""
  for k in "$@"; do s="$s,${m}x${k}x${n}"; done
  run bench_b1p0 40 $layout ${s#,} $methods
}
echo "== time against K"
sweep 1536 1536 nn lt,k26,k26:sg0:tc128 256 512 1024 2048 4096
sweep 1024 1024 nn lt,k26,k26:sg0:tc128 256 512 1024 2048 4096
sweep 2048 2048 nn lt,k26,k26:sg0 512 1024 2048 4096
sweep 2560 2560 nn lt,k26,k26:sg0:tc128 512 1024 2048 4096
sweep 512 512 nn lt,k26 512 2048 8192
sweep 4096 576 nt lt,k26,k26:sg0:tc128 896 1792 3584 7168
sweep 4096 256 nt lt,k26 1792 3584 7168
sweep 128 576 nt lt,k26 1792 7168
echo "== the same with two steps in a turn and test_wait"
run bench 30 nn 1536x256x1536,1536x1024x1536,1536x4096x1536 lt,k26,k26:sg0:tc128
echo "run h finished at $SECONDS s"
