#!/bin/bash
set -eu
for tool in memcheck racecheck; do
    timeout -k 2 25 compute-sanitizer --tool "$tool" --error-exitcode 7 --print-limit 8 \
        --kernel-name kns=k2810short_gemm --kernel-name kns=k2810batch_gemm /root/runs/k28/verify
done
