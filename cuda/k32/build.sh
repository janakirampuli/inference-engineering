#!/bin/bash
set -euo pipefail
d=/root/runs/k32
mkdir -p "$d"
if [[ ! -s /root/runs/k31/test.so ]]; then bash cuda/k31/build.sh; fi
nvcc -O3 -std=c++17 -gencode arch=compute_100a,code=sm_100a -Icuda cuda/k32/verify.cu \
    -L/usr/local/cuda/lib64/stubs -lcuda -lnvidia-ml -o "$d/verify" &
pid=$!
nvcc -O3 -std=c++17 -gencode arch=compute_100a,code=sm_100a -Icuda -Xptxas=-v \
    -shared -Xcompiler=-fPIC,-fno-gnu-unique,-fvisibility=hidden cuda/k32/test.cu \
    -L/usr/local/cuda/lib64/stubs -lcuda -lnvidia-ml -o "$d/test.so"
wait "$pid"
cuobjdump -sass "$d/test.so" > "$d/test.sass"
awk '/Function : / {f=$3} f ~ /^_ZN3k32/ && /UTCHMMA|UTMALDG|ELECT|YIELD|BRA.DIV|SYNCS/ {
    split(($2 ~ /^@/ ? $3 : $2),a,"."); count[f,a[1]]++; all[f]=1}
    END {for (f in all) print f,"umma",count[f,"UTCHMMA"]+0,"elect",count[f,"ELECT"]+0,
    "yield",count[f,"YIELD"]+0,"div",count[f,"BRA"]+0,"sync",count[f,"SYNCS"]+0}' "$d/test.sass" | sort
