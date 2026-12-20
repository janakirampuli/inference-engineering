#!/bin/bash
cd /root
B=/root/runs/k24/bin
nvidia-smi --query-gpu=name,power.limit,power.draw,temperature.gpu --format=csv,noheader
P=e2:chunk:ov:gap20:ru0:ga0
T=st320:pc1300:df2:cy
FIN=$P:g2:$T
F='^us |^host|start of each cluster|^check before.* 0 with errors, 0 elements off'
G=dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sectors_op_read.sum
V=k23,e1:rr:st350:pc700:g2,$P:$T,$FIN,$FIN:dbg4,$FIN:tr,$FIN:sw,$FIN:el
NCU=$(command -v ncu || ls /usr/local/cuda*/bin/ncu 2>/dev/null | head -1)
echo "== counters 1"
timeout 60 $NCU --profile-from-start off --clock-control none --cache-control none --csv --page raw --metrics $G $B/bench prof $V 2 2>&1 | grep -E '^prof |^"ID"|bf16gemm|rror|^L2'
echo "== random, long"
timeout 85 $B/bench 7 2000 0 blas,k23,$FIN 5 | grep -vE "$F"
echo "== signed"
timeout 40 $B/bench 5 2000 1 blas,k23,$FIN | grep -vE "$F"
