#!/bin/bash
cd /root
B=/root/runs/k24/bin
nvidia-smi --query-gpu=name,power.limit,power.draw,temperature.gpu --format=csv,noheader
P=e2:chunk:ov:gap20:ru0:ga0
T=st320:pc1300:df2:cy
FIN=$P:g2:$T
F='^us |^host|start of each cluster|^check before.* 0 with errors, 0 elements off'
G=dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sectors_op_read.sum
NCU=$(command -v ncu || ls /usr/local/cuda*/bin/ncu 2>/dev/null | head -1)
echo "== random, default set aside"
timeout 60 $B/bench 5 2000 0 blas,k23,$FIN,$FIN:ka47,$FIN:kb23,$FIN:ka22:kb12,$FIN:el | grep -vE "$F"
echo "== random, 8 of 16 set aside"
K24_L2P=63.25 timeout 60 $B/bench 5 2000 0 blas,k23,$FIN,$FIN:kb63,$FIN:ka64:kb31,$FIN:kb48,$FIN:el | grep -vE "$F"
echo "== random, 10 of 16 set aside"
K24_L2P=80 timeout 60 $B/bench 5 2000 0 blas,k23,$FIN,$FIN:kb64,$FIN:ka30:kb64,$FIN:ka64:kb47,$FIN:el | grep -vE "$F"
echo "== counters, 10 of 16 set aside"
K24_L2P=80 timeout 50 $NCU --profile-from-start off --clock-control none --cache-control none --csv --page raw --metrics $G $B/bench prof k23,$FIN,$FIN:kb64,$FIN:ka30:kb64,$FIN:ka64:kb47,$FIN:el 2 2>&1 | grep -E '^prof |^"ID"|bf16gemm|rror|^L2'
echo "== counters, default set aside"
timeout 40 $NCU --profile-from-start off --clock-control none --cache-control none --csv --page raw --metrics $G $B/bench prof $FIN,$FIN:ka47,$FIN:kb23,$FIN:el 2 2>&1 | grep -E '^prof |^"ID"|bf16gemm|rror|^L2'
