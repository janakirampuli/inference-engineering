#!/bin/bash
set -euo pipefail
d=/root/runs/k30
if [[ ${1:-} == build ]]; then
    mkdir -p "$d"
    bash cuda/k30/build.sh &
    wrapper=$!
    flags=(-O3 -std=c++17 -gencode arch=compute_100a,code=sm_100a -Icuda -Xptxas=-v)
    libs=(-L/usr/local/cuda/lib64/stubs -lcuda -lnvidia-ml)
    nvcc "${flags[@]}" cuda/k30/verify_queue.cu "${libs[@]}" -o "$d/verify_queue" &
    test=$!
    nvcc "${flags[@]}" -shared -Xcompiler=-fPIC,-fno-gnu-unique,-fvisibility=hidden cuda/k30/queue.cu \
        "${libs[@]}" -o "$d/queue.so"
    wait "$wrapper"
    wait "$test"
    exit 0
fi
for tool in memcheck racecheck; do
    timeout -k 2 25 compute-sanitizer --tool "$tool" --error-exitcode 7 --print-limit 8 \
        --kernel-name kns=k306queued "$d/verify_queue" "${@}"
done
if [[ ${1:-} == cube ]]; then
    python3 cuda/k30/bench.py nn:4096x4096x4096 methods=k28,k30,lt,blas,dg rounds=31
    exit 0
fi
python3 cuda/k30/bench.py \
    nn:4096x1024x4096,nn:4096x1280x4096,nn:4096x1536x4096,nn:4096x1792x4096,nn:4096x2048x4096 \
    methods=k28,k30,lt,blas rounds=21
python3 cuda/k30/bench.py nn:4096x4096x4096 methods=normal,packed prof=0 row=1 rows=9 ms=150
