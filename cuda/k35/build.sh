#!/bin/bash
set -euo pipefail
d=/root/runs/k35
base=/root/runs/k34
mkdir -p "$d"
if [[ ! -s "$base/test.sass" || ! -s "$base/libtiles.so" ]]; then bash cuda/k34/build.sh; fi
opts=(-O3 -std=c++17 -gencode arch=compute_100a,code=sm_100a -Icuda -Xcompiler=-fPIC,-fno-gnu-unique,-fvisibility=hidden)
libs=(-L/usr/local/cuda/lib64/stubs -lcuda -lnvidia-ml -L"$base" -ltiles -Xlinker -rpath -Xlinker "$base")
nvcc "${opts[@]}" -c cuda/k35/verify.cu -o "$d/verify.o" &
check=$!
nvcc "${opts[@]}" -Xptxas=-v -shared cuda/k35/test.cu "${libs[@]}" -o "$d/test.so"
wait "$check"
nvcc "$d/verify.o" "$d/test.so" "${libs[@]}" -Xlinker -rpath -Xlinker "$d" -o "$d/verify"
cuobjdump -sass "$d/test.so" > "$d/test.sass"
# Older controls predate the optional RowBand=1 template parameter.
normalize='/Function : _ZN3k324ring/s/ELi1EEEv14CUtensorMap/EEEv14CUtensorMap/'
sed "$normalize" "$d/test.sass" > "$d/compare.sass"
sed "$normalize" "$base/test.sass" > "$d/base.sass"
python3 cuda/k32/compare.py "$d/base.sass" "$d/compare.sass"
if [[ -s "$d/first.sass" ]]; then
    python3 cuda/k32/compare.py "$d/first.sass" "$d/compare.sass"
fi
awk '/Function : / {f=$3} f ~ /^_ZN3k35/ && /UTCHMMA|UTMALDG|UTMASTG|ELECT/ {
    split(($2 ~ /^@/ ? $3 : $2),a,"."); count[f,a[1]]++; all[f]=1}
    END {for (f in all) print f,"mma",count[f,"UTCHMMA"]+0,"elect",count[f,"ELECT"]+0,
    "load",count[f,"UTMALDG"]+0,"store",count[f,"UTMASTG"]+0}' "$d/test.sass" | sort
