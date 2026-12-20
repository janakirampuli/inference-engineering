#!/bin/bash
set -euo pipefail
d=/root/runs/k36
base=/root/runs/k35
mkdir -p "$d"
if [[ ! -s "$base/test.so" || ! -s "$base/test.sass" ]]; then bash cuda/k35/build.sh; fi
opts=(-O3 -std=c++17 -gencode arch=compute_100a,code=sm_100a -Icuda -Xcompiler=-fPIC,-fno-gnu-unique,-fvisibility=hidden)
libs=(-L/usr/local/cuda/lib64/stubs -lcuda -lnvidia-ml -L/root/runs/k34 -ltiles -Xlinker -rpath -Xlinker /root/runs/k34)
nvcc "${opts[@]}" -Xptxas=-v -shared cuda/k36/launch.cu "${libs[@]}" -o "$d/libcurrent.so" &
current=$!
nvcc "${opts[@]}" -c cuda/k36/verify.cu -o "$d/verify.o" &
verify=$!
if [[ ${1:-all} != current ]]; then
    nvcc "${opts[@]}" -c cuda/k36/test.cu -o "$d/test.o"
fi
wait "$current"
wait "$verify"
libs+=(-L"$d" -lcurrent -Xlinker -rpath -Xlinker "$d")
if [[ ${1:-all} != current ]]; then
    nvcc -shared "$d/test.o" "${libs[@]}" -o "$d/test.so"
    cuobjdump -sass "$d/test.so" > "$d/test.sass"
    python3 cuda/k32/compare.py "$base/test.sass" "$d/test.sass"
else
    cp "$d/current.sass" "$d/before.sass"
fi
nvcc "$d/verify.o" "$d/test.so" "${libs[@]}" -o "$d/verify"
cuobjdump -sass "$d/libcurrent.so" > "$d/current.sass"
if [[ ${1:-all} == current ]]; then python3 cuda/k32/compare.py "$d/before.sass" "$d/current.sass"; fi
awk '/Function : / {f=$3} f ~ /^_ZN3k3/ && /UTCHMMA|UTMALDG|UTMASTG|ELECT/ {
    split(($2 ~ /^@/ ? $3 : $2),a,"."); count[f,a[1]]++; all[f]=1}
    END {for (f in all) print f,"mma",count[f,"UTCHMMA"]+0,"elect",count[f,"ELECT"]+0,
    "load",count[f,"UTMALDG"]+0,"store",count[f,"UTMASTG"]+0}' "$d/current.sass" | sort
