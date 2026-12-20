#!/bin/bash
# Where the time and the energy of a launch go: the long pass (energy from NVML) for kernel 24's final setting
# with parts switched off in the build with switches (dbg, added up: 4 no stores of C, 8 copies of A and B only
# in the first 6 steps, 16 no products). dbg0 is that build with nothing switched off.
#   MODAL_PROFILE=fallback uv run modal run cuda/k24/mrun.py --gpu "bash cuda/k24/run_split.sh" --tag split --gpu-timeout 235
# The last call sets aside 10/16 of L2 for marked lines without the reset of the marks between methods.
cd /root
B=/root/runs/k24/bin
nvidia-smi --query-gpu=name,power.limit,power.draw,temperature.gpu --format=csv,noheader
FIN=e2:chunk:ov:gap20:ru0:ga0:g2:st320:pc1300:df2:cy
F='^host|^us |start of each cluster|^check before.* 0 with errors, 0 elements off'
export K24_NORESET=1
echo "== split, random"
timeout 75 $B/bench 0 2000 0 blas,$FIN,$FIN:dbg0,$FIN:dbg4,$FIN:dbg8,$FIN:dbg12 3 | grep -vE "$F"
echo "== split without products, random"
timeout 60 $B/bench 0 2000 0 $FIN:dbg16,$FIN:dbg20,$FIN:dbg24,$FIN:dbg28 3 | grep -vE "$F"
echo "== split, zeros"
timeout 60 $B/bench 0 2000 3 $FIN,$FIN:dbg0,$FIN:dbg4,$FIN:dbg8,$FIN:dbg12 2 | grep -vE "$F"
echo "== 10 of 16 set aside, no reset"
K24_L2P=80 timeout 40 $B/bench 3 2000 0 blas,k23,$FIN,$FIN:el | grep -vE "$F"
