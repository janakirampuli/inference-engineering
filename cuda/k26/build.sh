#!/bin/bash
# CPU-only build of the bench and the probe for kernel 26. mrun.py runs it inside the container:
#   MODAL_PROFILE=fallback uv run modal run cuda/k26/mrun.py --build "bash cuda/k26/build.sh" --tag build
# The binaries go to /root/runs/k26/bin on the runs volume and the machine code to /root/runs/k26/sass.
# The build stops if the test of the plans fails. -I cuda finds utils/cuda_utils.cuh.
#   build.sh probe    builds only the probe
set -u
cd /root
BIN=/root/runs/k26/bin; mkdir -p $BIN /root/runs/k26/sass
FLAGS="-O3 -std=c++17 -gencode arch=compute_100a,code=sm_100a -I cuda"
LIBS="-L/usr/local/cuda/lib64/stubs -lcublas -lcublasLt -lcuda -lnvidia-ml"
rm -f $BIN/probe /tmp/probe_note.log
# the probe measures fence.proxy.async.global too, if the assembler knows that form
( nvcc $FLAGS -DPROBE_FENCE_GLOBAL cuda/k26/probe.cu -L/usr/local/cuda/lib64/stubs -lcuda -o $BIN/probe > /tmp/probe.log 2>&1 || {
    echo "the probe did not build with fence.proxy.async.global, so it is built without that form:" > /tmp/probe_note.log
    grep -E "rror" /tmp/probe.log | head -5 >> /tmp/probe_note.log
    nvcc $FLAGS cuda/k26/probe.cu -L/usr/local/cuda/lib64/stubs -lcuda -o $BIN/probe > /tmp/probe.log 2>&1
  } ) &
if [ "${1:-}" = probe ]; then
  wait
  cat /tmp/probe_note.log 2>/dev/null
  grep -E "rror|warning" /tmp/probe.log | head -40
  cuobjdump -sass $BIN/probe > /root/runs/k26/sass/probe.sass 2>/dev/null
  if [ -x $BIN/probe ]; then echo "built probe from cuda/k26"; exit 0; else echo "build failed"; exit 1; fi
fi
rm -f $BIN/bench $BIN/bench_*
g++ -std=c++17 -O2 cuda/k26/plan_test.cpp -o /tmp/plan_test || { echo "plan_test did not compile"; exit 1; }
# the test of the plans runs beside the compiles (it takes a few minutes)
( /tmp/plan_test > /tmp/plan_test.log 2>&1; echo $? > /tmp/plan_test.rc ) &
# Every binary is the same bench. bench_trace has a few marks in the kernel that say where the cycles of a launch go,
# all outside the loops of the steps. bench_tracef has the marks of the start and of every step as well, which slow
# those loops. The others are the controls of the early ask: p0 without it (the kernel as it was before), a2 with the
# early ask inside the copy warps' part (K26_EARLY_AT), p2 with 2 early steps, p2a2 with both. A flag list uses +
# for a space
VARIANTS="bench: bench_p0:-DK26_PRIME=0 bench_a2:-DK26_EARLY_AT=2 bench_p2:-DK26_PRIME=2 bench_p2a2:-DK26_PRIME=2+-DK26_EARLY_AT=2"
NAMES=""
for v in $VARIANTS; do
  n=${v%%:*}; f=${v#*:}; f=${f//+/ }
  NAMES="$NAMES $n ${n/bench/bench_trace}"
  nvcc $FLAGS -Xptxas=-v $f cuda/k26/bench.cu $LIBS -o $BIN/$n > /tmp/$n.log 2>&1 &
  nvcc $FLAGS -DK26_TRACE $f cuda/k26/bench.cu $LIBS -o $BIN/${n/bench/bench_trace} > /tmp/${n/bench/bench_trace}.log 2>&1 &
done
nvcc $FLAGS -DK26_TRACE -DK26_TRACE_FULL cuda/k26/bench.cu $LIBS -o $BIN/bench_tracef > /tmp/bench_tracef.log 2>&1 &
NAMES="$NAMES bench_tracef"
wait
tail -1 /tmp/plan_test.log
if [ "$(cat /tmp/plan_test.rc)" != 0 ]; then echo "the test of the plans failed"; exit 1; fi
cat /tmp/probe_note.log 2>/dev/null
grep -E "rror|warning" /tmp/probe.log | head -40
ok=1
for n in $NAMES; do
  grep -E "rror|warning" /tmp/$n.log | grep -v "ptxas info" | head -20
  [ -x $BIN/$n ] || { echo "$n did not build"; ok=0; }
done
# registers, stack and spills of each kernel of each binary without marks, and its machine code
for v in $VARIANTS; do
  n=${v%%:*}
  echo "== $n"
  grep -E -A2 "Function properties for .*k26.*gemm" /tmp/$n.log | grep -vE "^--$" | sed -E 's/ptxas info    : //' | paste - - - \
    | sed -E 's/Function properties for //' | cut -c1-230
  cuobjdump -sass $BIN/$n > /root/runs/k26/sass/$n.sass 2>/dev/null
done
cuobjdump -sass $BIN/probe > /root/runs/k26/sass/probe.sass 2>/dev/null
if [ $ok = 1 ] && [ -x $BIN/probe ]; then echo "built$NAMES and probe from cuda/k26"; else echo "build failed"; exit 1; fi
