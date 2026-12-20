#!/bin/bash
set -euo pipefail
for tool in memcheck racecheck; do
    timeout -k 2 24 compute-sanitizer --tool "$tool" --error-exitcode 7 --print-limit 8 \
        --kernel-name kns=k304tile /root/runs/k30/verify
done
# DeepGEMM already has binaries for these shapes in the shared JIT cache.
python3 cuda/k30/bench.py \
    nn:1024x256x1896,nn:1000x512x1896,nn:1536x1536x1536,nn:1024x1024x1024,nn:512x1024x512,nn:1001x1008x1000,nn:4096x4096x4096 \
    methods=k28,k30,lt,blas,dg
python3 cuda/k30/bench.py \
    nn:1024x256x1920,nn:1000x512x1920,nn:1280x384x1536,nn:1024x1024x2048,nn:2048x512x1024,nn:768x512x2944,nn:896x1024x1280,nn:2048x1024x512,nn:1408x256x1664,nn:1664x384x1280,nn:1408x512x1664,nn:1280x1024x1792,nn:1152x1536x1792,nn:1152x1024x960,nn:640x1024x1664,nn:640x1024x896 \
    methods=k28,k30,lt,blas
