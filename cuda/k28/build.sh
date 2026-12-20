#!/bin/bash
set -euo pipefail
dir=/root/runs/k28
mkdir -p "$dir"
flags=(-O3 -std=c++17 -gencode arch=compute_100a,code=sm_100a -Icuda -Xptxas=-v)
libs=(-L/usr/local/cuda/lib64/stubs -lcuda -lnvidia-ml)
if [[ ! -s /root/runs/k27/libk27.so ]]; then
    bash cuda/k27/build.sh
fi
nvcc "${flags[@]}" cuda/k28/verify.cu "${libs[@]}" -o "$dir/verify" &
pid=$!
# Both libraries instantiate K26. The shared-memory attribute cache must be local
# to each copy of the CUDA kernel, even when both are loaded by the same process.
nvcc "${flags[@]}" -shared -Xcompiler=-fPIC,-fno-gnu-unique,-fvisibility=hidden cuda/k28/short.cu "${libs[@]}" -o "$dir/short.so"
wait "$pid"
nm -C /root/runs/k27/libk27.so "$dir/short.so" | grep 'gemm_upload.*::attr'
if nm -DC "$dir/short.so" | grep 'gemm_upload.*::attr'; then exit 1; fi
cuobjdump -sass "$dir/short.so" > "$dir/short.sass"
python3 cuda/k26/sass_loops.py previous=/root/runs/k27/libk27.sass k28="$dir/short.sass" | tail -4
