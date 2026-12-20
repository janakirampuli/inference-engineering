#!/bin/bash
# Run on B200 after build.sh. Zero rounds selects signed inputs and checks all of C against FP64.
set -eu
bench=/root/runs/k27/bench
"$bench" 0 4096x128x4096/0,k27 4096x512x4096/0,k27 4096x1024x4096/0,k27 4096x2048x4096/0,k27 \
    4096x7168x576/1,k27 2560x2560x2560/0,k27 4096x4096x4096/0,k27 4096x4096x4100/1,k27
for tool in memcheck racecheck; do
    timeout -k 2 35 compute-sanitizer --tool "$tool" --error-exitcode 7 --print-limit 8 \
        --kernel-name kns=k275tiles --kernel-name kns=k264gemm "$bench" 0 \
        129x200x520/0,k27 257x584x512/0,k27 257x520x288/1,2x144s \
        256x136x19328/0,2x128 256x320x26880/0,k27 2560x576x2560/0,k27
done
