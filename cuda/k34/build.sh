#!/bin/bash
set -euo pipefail
d=/root/runs/k34
mkdir -p "$d"
if [[ ! -s /root/runs/k33/test.so ]]; then bash cuda/k33/build.sh; fi
opts=(-O3 -std=c++17 -gencode arch=compute_100a,code=sm_100a -Icuda -Xcompiler=-fPIC,-fno-gnu-unique,-fvisibility=hidden)
libs=(-L/usr/local/cuda/lib64/stubs -lcuda -lnvidia-ml)
nvcc "${opts[@]}" -Xptxas=-v -shared cuda/k34/launch.cu "${libs[@]}" -o "$d/libtiles.so" &
tiles=$!
nvcc "${opts[@]}" -c cuda/k34/verify.cu -o "$d/verify.o" &
check=$!
if [[ ${1:-all} != tiles ]]; then
    nvcc "${opts[@]}" -c cuda/k34/test.cu -o "$d/test.o"
fi
wait "$tiles"
wait "$check"
libs+=(-L"$d" -ltiles -Xlinker -rpath -Xlinker "$d")
nvcc "$d/verify.o" "${libs[@]}" -o "$d/verify"
if [[ ${1:-all} == tiles ]]; then
    test -s "$d/test.so"
    cp "$d/tiles.sass" "$d/old.sass"
else
    nvcc -shared "$d/test.o" "${libs[@]}" -o "$d/test.so"
    cuobjdump -sass "$d/test.so" > "$d/test.sass"
    python3 cuda/k32/compare.py /root/runs/k33/test.sass "$d/test.sass"
fi
cuobjdump -sass "$d/libtiles.so" > "$d/tiles.sass"
if [[ ${1:-all} == tiles ]]; then
    python3 cuda/k32/compare.py "$d/old.sass" "$d/tiles.sass"
fi
awk '/Function : / {f=$3} f ~ /^_ZN3k34/ && /UTCHMMA|UTMALDG|ELECT|YIELD|BRA.DIV|SYNCS|UTMASTG/ {
    split(($2 ~ /^@/ ? $3 : $2),a,"."); count[f,a[1]]++; all[f]=1}
    END {for (f in all) print f,"mma",count[f,"UTCHMMA"]+0,"elect",count[f,"ELECT"]+0,
    "load",count[f,"UTMALDG"]+0,"store",count[f,"UTMASTG"]+0,"div",count[f,"BRA"]+0}' "$d/tiles.sass" | sort
