#!/bin/bash
# CPU-only build of the bench for kernel 24. mrun.py runs it inside the container:
#   MODAL_PROFILE=fallback uv run modal run cuda/k24/mrun.py --build "bash cuda/k24/build.sh" --tag build
# The binary goes to /root/runs/k24/bin/bench on the runs volume and its machine code to /root/runs/k24/sass.
# bf16gemm_22.cu here is the repo's kernel 22 with a guard around its main, so that kernel 23 can include it;
# -I cuda finds utils/cuda_utils.cuh.
set -u
cd /root
BIN=/root/runs/k24/bin; mkdir -p $BIN /root/runs/k24/sass
rm -f $BIN/bench
nvcc -O3 -std=c++17 -gencode arch=compute_100a,code=sm_100a -Xptxas=-v -I cuda cuda/k24/bench.cu \
  -L/usr/local/cuda/lib64/stubs -lcublas -lcublasLt -lcuda -lnvidia-ml -o $BIN/bench > /tmp/bench.log 2>&1
grep -E "rror|warning" /tmp/bench.log | grep -v "ptxas info" | head -40
# registers, stack and spills of each kernel
grep -E -A2 "Function properties for .*bf16gemm" /tmp/bench.log | grep -vE "^--$" | sed -E 's/ptxas info    : //' | paste - - - \
  | sed -E 's/Function properties for //' | cut -c1-260
cuobjdump -sass $BIN/bench > /root/runs/k24/sass/bench.sass 2>/dev/null
if [ -x $BIN/bench ]; then echo "built bench from cuda/k24"; else echo "build failed"; exit 1; fi
