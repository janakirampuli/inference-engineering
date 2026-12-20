#!/bin/bash
# The confirmation of kernel 24's final setting against cuBLAS (GemmEx and the best Lt plan), kernel 23 and the
# setting of run 14, on one B200. Each bench call checks all of C against an FP64 product before and after timing.
#   MODAL_PROFILE=fallback uv run modal run cuda/k24/mrun.py --gpu "bash cuda/k24/run_confirm.sh" --tag confirm --gpu-timeout 235
# K24_NORESET=1: no method here marks lines in L2, so the bench does not reset the marks between methods.
cd /root
B=/root/runs/k24/bin
nvidia-smi --query-gpu=name,power.limit,power.draw,temperature.gpu --format=csv,noheader
P=e2:chunk:ov:gap20:ru0:ga0
FIN=$P:g2:st320:pc1300:df2:cy
OLD=$P:nc:g2:st175:pc1500
F='^host|start of each cluster|^check before.* 0 with errors, 0 elements off'
export K24_NORESET=1
echo "== random"
timeout 60 $B/bench 9 2000 0 blas,lt,k23,$OLD,$FIN | grep -vE "$F"
echo "== signed"
timeout 45 $B/bench 5 2000 1 blas,lt,k23,$FIN | grep -vE "$F"
echo "== zeros"
timeout 45 $B/bench 5 2000 3 blas,lt,k23,$FIN | grep -vE "$F"
echo "== long, random"
timeout 75 $B/bench 0 2000 0 blas,lt,k23,$FIN 6 | grep -vE "$F"
