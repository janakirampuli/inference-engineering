#!/bin/bash
set -euo pipefail
d=/root/runs/k31
mkdir -p "$d"
if [[ ! -s /root/runs/k30/stream.so ]]; then bash cuda/k30/build.sh; fi
nvcc -O3 -std=c++17 -gencode arch=compute_100a,code=sm_100a -Icuda cuda/k31/verify.cu \
    -L/usr/local/cuda/lib64/stubs -lcuda -lnvidia-ml -o "$d/verify"
nvcc -O3 -std=c++17 -gencode arch=compute_100a,code=sm_100a -Icuda -Xptxas=-v \
    -shared -Xcompiler=-fPIC,-fno-gnu-unique,-fvisibility=hidden cuda/k31/test.cu \
    -L/usr/local/cuda/lib64/stubs -lcuda -lnvidia-ml -o "$d/test.so"
cuobjdump -sass "$d/test.so" > "$d/test.sass"
awk '/Function : / {f=$3} /HMMA|LDSM|LDGSTS|UTCHMMA|UTMALDG/ && f ~ /^_ZN3k31/ {
       split(($2 ~ /^@/ ? $3 : $2), a, "."); count[f,a[1]]++; all[f]=1}
     END {for (f in all) print f,"mma",count[f,"HMMA"],"cp",count[f,"LDGSTS"],"ldsm",count[f,"LDSM"],"umma",count[f,"UTCHMMA"]}' "$d/test.sass" | sort
