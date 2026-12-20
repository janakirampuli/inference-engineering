#!/bin/bash
# Compute Sanitizer on kernel 25. memcheck reports reads and writes outside of the memory of a kernel, and racecheck
# reports races on shared memory. The sizes are small, because a launch under the sanitizer is many times slower.
# 512x512x2304 on 4 clusters has cut tiles, steps with two items, sets of sums that are used again and stores that
# are spread out in time. 256x512x256 is one tile in 4 pieces. The other two sizes end off the grid of tiles.
#   MODAL_PROFILE=fallback uv run modal run cuda/k25/mrun.py --gpu "bash cuda/k25/run_san.sh" --tag san --gpu-timeout 235
cd /root
B=/root/runs/k25/bin
S=$(command -v compute-sanitizer || ls /usr/local/cuda*/bin/compute-sanitizer 2>/dev/null | head -1)
if [ -z "$S" ]; then echo "compute-sanitizer is not in the image"; exit 1; fi
$S --version 2>&1 | head -2
one() {
  local limit=$1 tool=$2; shift 2
  echo "== $tool: bench loop $*"
  timeout -k 2 $limit $S --tool $tool --error-exitcode 9 --print-limit 5 $B/bench loop "$@" 2>&1 | grep -vE "^device" | tail -8 | cut -c1-300
  echo "exit ${PIPESTATUS[0]}"
}
one 30 memcheck nn 512x512x2304 k25:cl4:d5 2
one 25 memcheck nn 256x512x256 k25:pieces4:mp1:head0 2
one 25 memcheck nn 300x200x520 k25 2
one 25 memcheck nt 257x72x264 k25 2
one 30 racecheck nn 512x512x2304 k25:cl4:d5 2
echo "san finished"
