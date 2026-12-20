#!/bin/bash
set -euo pipefail
d=/root/runs/k37
if [[ ${1:-} == run ]]; then
    temp=$(mktemp -d)
    trap 'rm -rf -- "$temp"' EXIT
    cd "$temp"
    "$d/inspect" | tee launch.log
    python3 /root/cuda/k37/instructions.py
    exit
fi
c=/usr/local/cuda
p=/usr/local/lib/python3.12/site-packages/nvidia/cu13
mkdir -p "$d"
g++ -O2 -std=c++17 -I"$c/include" -I"$p/include" cuda/k37/inspect.cpp -o "$d/inspect" \
    -L"$c/lib64" -L"$p/lib" -L/root/runs/k26/bin -Wl,-rpath,"$c/lib64:$p/lib:/root/runs/k26/bin" \
    -lk26 -lcudart -l:libcupti.so.13 -Wl,--no-as-needed -L"$c/lib64/stubs" -lcuda -lnvidia-ml -lcublas -lcublasLt
