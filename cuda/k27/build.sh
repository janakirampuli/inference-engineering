#!/bin/bash
# Build in the CPU container used by cuda/k26/mrun.py.
set -euo pipefail
dir=/root/runs/k27
mkdir -p "$dir"
flags=(-O3 -std=c++17 -gencode arch=compute_100a,code=sm_100a -Icuda -Xptxas=-v)
libs=(-L/usr/local/cuda/lib64 -lcublas -lcublasLt -L/usr/local/cuda/lib64/stubs -lcuda -lnvidia-ml)
nvcc "${flags[@]}" cuda/k27/bench.cu "${libs[@]}" -o "$dir/bench" &
bench=$!
nvcc "${flags[@]}" -shared -Xcompiler -fPIC cuda/k27/profile.cu "${libs[@]}" -o "$dir/libk27.so"
wait "$bench"
cuobjdump -sass "$dir/libk27.so" > "$dir/libk27.sass"
baseline=/root/runs/k26/sass/libk26.sass
if test -s "$baseline"; then
    python3 cuda/k26/sass_loops.py baseline="$baseline" k27="$dir/libk27.sass" | tail -4
fi
