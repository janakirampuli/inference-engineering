#!/bin/bash
# Marks on the tiles of B (kb<N>: the copies of B of the first N of 64 steps tell L2 to keep their lines) with
# 5/16, 6/16 and 8/16 of L2 set aside for marked lines. N is chosen so that the marked part of B fits in a half
# of the set-aside room. Timing first, then the reads and writes of memory per launch from Nsight Compute.
#   MODAL_PROFILE=fallback uv run modal run cuda/k24/mrun.py --gpu "bash cuda/k24/run_marks.sh" --tag marks --gpu-timeout 235
cd /root
B=/root/runs/k24/bin
nvidia-smi --query-gpu=name,power.limit,power.draw,temperature.gpu --format=csv,noheader
FIN=e2:chunk:ov:gap20:ru0:ga0:g2:st320:pc1300:df2:cy
F='^host|start of each cluster|^check before.* 0 with errors, 0 elements off'
G=dram__bytes_read.sum,dram__bytes_write.sum,lts__t_sectors_op_read.sum
NCU=$(command -v ncu || ls /usr/local/cuda*/bin/ncu 2>/dev/null | head -1)
for cfg in "39.5 39" "47.4 47" "63.25 63"; do
  set -- $cfg
  echo "== random, K24_L2P=$1, kb$2"
  K24_L2P=$1 timeout 40 $B/bench 9 2000 0 blas,$FIN,$FIN:kb$2 | grep -vE "$F"
done
for cfg in "39.5 39" "47.4 47" "63.25 63"; do
  set -- $cfg
  echo "== counters, K24_L2P=$1, kb$2"
  K24_L2P=$1 timeout 30 $NCU --profile-from-start off --clock-control none --cache-control none --csv --page raw --metrics $G \
    $B/bench prof $FIN,$FIN:kb$2 2 2>&1 | grep -E '^prof |^"ID"|bf16gemm|rror|^L2'
done
