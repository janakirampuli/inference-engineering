#!/bin/bash
set -euo pipefail
d=/root/runs/k33
mkdir -p "$d"
if [[ ! -s /root/runs/k32/test.so ]]; then bash cuda/k32/build.sh; fi
nvcc -O3 -std=c++17 -gencode arch=compute_100a,code=sm_100a -Icuda cuda/k33/verify.cu \
    -L/usr/local/cuda/lib64/stubs -lcuda -lnvidia-ml -o "$d/verify" &
pid=$!
nvcc -O3 -std=c++17 -gencode arch=compute_100a,code=sm_100a -Icuda -Xptxas=-v \
    -shared -Xcompiler=-fPIC,-fno-gnu-unique,-fvisibility=hidden cuda/k33/test.cu \
    -L/usr/local/cuda/lib64/stubs -lcuda -lnvidia-ml -o "$d/test.so"
wait "$pid"
cuobjdump -sass "$d/test.so" > "$d/test.sass"
awk '/Function : / {f=$3} f ~ /^_ZN3k33|^_ZN3k324ring.*Lb1EEEv/ && /UTCHMMA|UTMALDG|ELECT|YIELD|BRA.DIV|SYNCS|UTMASTG/ {
    split(($2 ~ /^@/ ? $3 : $2),a,"."); count[f,a[1]]++; all[f]=1}
    END {for (f in all) print f,"mma",count[f,"UTCHMMA"]+0,"elect",count[f,"ELECT"]+0,
    "load",count[f,"UTMALDG"]+0,"store",count[f,"UTMASTG"]+0,"div",count[f,"BRA"]+0}' "$d/test.sass" | sort
# Ignore the new default template argument only in the name of each old ring.
sed '/Function : _ZN3k324ring/s/Lb0EEEv/EEv/' "$d/test.sass" > "$d/compare.sass"
python3 cuda/k32/compare.py /root/runs/k32/test.sass "$d/compare.sass"
