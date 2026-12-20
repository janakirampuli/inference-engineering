#!/bin/bash
set -euo pipefail
d=/root/runs/k30
mkdir -p "$d"
if [[ ! -s /root/runs/k28/short.so ]]; then
    bash cuda/k28/build.sh
fi
nvcc -O3 -std=c++17 -gencode arch=compute_100a,code=sm_100a -Icuda cuda/k30/verify.cu \
    -L/usr/local/cuda/lib64/stubs -lcuda -lnvidia-ml -o "$d/verify" &
pid=$!
nvcc -O3 -std=c++17 -gencode arch=compute_100a,code=sm_100a -Icuda -Xptxas=-v \
    -shared -Xcompiler=-fPIC,-fno-gnu-unique,-fvisibility=hidden cuda/k30/stream.cu \
    -L/usr/local/cuda/lib64/stubs -lcuda -lnvidia-ml -o "$d/stream.so"
wait "$pid"
if nm -DC "$d/stream.so" | grep 'gemm_upload.*::attr'; then exit 1; fi
cuobjdump -sass "$d/stream.so" > "$d/stream.sass"
python3 cuda/k26/sass_loops.py k28=/root/runs/k28/short.sass k30="$d/stream.sass" | tail -4
awk '/Function : / {f=$3} /SYNCS|UTMALDG|UTCHMMA|LDTM/ && f ~ /^_ZN3k304tile/ {
       split(($2 ~ /^@/ ? $3 : $2), a, "."); count[f,a[1]]++; all[f]=1}
     END {for (f in all) print f, "mma",count[f,"UTCHMMA"], "copy",count[f,"UTMALDG"], "sync",count[f,"SYNCS"], "ldtm",count[f,"LDTM"]}' "$d/stream.sass" | sort
