#!/bin/bash
set -euo pipefail
d=/root/runs/k37
base=/root/runs/k36
mkdir -p "$d"
if [[ ! -s "$base/test.so" || ! -s "$base/test.sass" ]]; then bash cuda/k36/build.sh; fi
opts=(-O3 -std=c++17 -gencode arch=compute_100a,code=sm_100a -Icuda -Xcompiler=-fPIC,-fno-gnu-unique,-fvisibility=hidden)
libs=(-L/usr/local/cuda/lib64/stubs -lcuda -lnvidia-ml -L/root/runs/k34 -ltiles -Xlinker -rpath -Xlinker /root/runs/k34
      -L"$base" -lcurrent -Xlinker -rpath -Xlinker "$base")
nvcc "${opts[@]}" -Xptxas=-v -shared cuda/k37/launch.cu "${libs[@]}" -o "$d/libprofiled.so" &
current=$!
# The previous verifier uses only an opaque Gemm pointer and the same C API.
nvcc "${opts[@]}" -Dk36=k37 -c cuda/k36/verify.cu -o "$d/verify.o" &
verify=$!
if [[ ${1:-all} == current ]]; then
    cp "$d/profiled.sass" "$d/before.sass"
else
    nvcc "${opts[@]}" -c cuda/k37/test.cu -o "$d/test.o"
fi
wait "$current"
wait "$verify"
libs+=(-L"$d" -lprofiled -Xlinker -rpath -Xlinker "$d")
if [[ ${1:-all} != current ]]; then
    nvcc -shared "$d/test.o" "${libs[@]}" -o "$d/test.so"
    cuobjdump -sass "$d/test.so" > "$d/test.sass"
    python3 cuda/k32/compare.py "$base/test.sass" "$d/test.sass"
fi
nvcc "$d/verify.o" "$d/test.so" "${libs[@]}" -o "$d/verify"
cuobjdump -sass "$d/libprofiled.so" > "$d/profiled.sass"
if [[ ${1:-all} == current ]]; then python3 cuda/k32/compare.py "$d/before.sass" "$d/profiled.sass"; fi
PYTHONPATH=cuda/k37 python3 -c 'from instructions import inspect
with open("/root/runs/k37/profiled.sass") as f:
    inspect(f,lambda name: name.startswith(("_ZN3k37","_ZN3k366stream")))'
