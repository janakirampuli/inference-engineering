#!/bin/bash
# CPU-only build of the bench for kernel 25. mrun.py runs it inside the container:
#   MODAL_PROFILE=fallback uv run modal run cuda/k25/mrun.py --build "bash cuda/k25/build.sh" --tag build
# The binary goes to /root/runs/k25/bin/bench on the runs volume and its machine code to /root/runs/k25/sass.
# The build stops if the test of the plans fails. -I cuda finds utils/cuda_utils.cuh for kernels 22 and 24.
set -u
cd /root
BIN=/root/runs/k25/bin; mkdir -p $BIN /root/runs/k25/sass
rm -f $BIN/bench $BIN/bench_trace
g++ -std=c++17 -O2 cuda/k25/plan_test.cpp -o /tmp/plan_test || { echo "plan_test did not compile"; exit 1; }
/tmp/plan_test | tail -1
/tmp/plan_test > /dev/null || { echo "the test of the plans failed"; exit 1; }
FLAGS="-O3 -std=c++17 -gencode arch=compute_100a,code=sm_100a -I cuda"
LIBS="-L/usr/local/cuda/lib64/stubs -lcublas -lcublasLt -lcuda -lnvidia-ml"
# bench_trace is the same bench with marks in the kernel that say where the cycles of a launch go
nvcc $FLAGS -DK25_TRACE cuda/k25/bench.cu $LIBS -o $BIN/bench_trace > /tmp/bench_trace.log 2>&1 &
nvcc $FLAGS -Xptxas=-v cuda/k25/bench.cu $LIBS -o $BIN/bench > /tmp/bench.log 2>&1
wait
grep -E "rror|warning" /tmp/bench.log | grep -v "ptxas info" | head -60
grep -E "rror" /tmp/bench_trace.log | head -20
# registers, stack and spills of each kernel
grep -E -A2 "Function properties for .*(gemm|probe)" /tmp/bench.log | grep -vE "^--$" | sed -E 's/ptxas info    : //' | paste - - - \
  | sed -E 's/Function properties for //' | cut -c1-260
cuobjdump -sass $BIN/bench > /root/runs/k25/sass/bench.sass 2>/dev/null
if [ -x $BIN/bench ] && [ -x $BIN/bench_trace ]; then echo "built bench and bench_trace from cuda/k25"; else echo "build failed"; exit 1; fi
grep -c . /root/runs/k25/sass/bench.sass
