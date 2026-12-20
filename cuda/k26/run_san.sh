#!/bin/bash
# Compute Sanitizer on kernel 26. memcheck reports reads and writes outside of the memory of a kernel, and racecheck
# reports races on shared memory. The sizes are small, because a launch under the sanitizer is many times slower.
# The plans with cl4 and cl2 give every block several whole tiles of 7 or 8 steps, so a block asks for 4 steps early
# (K26_PRIME) and its copy loop goes on from step 4: 300x448x520 with tiles of 128 x 128, two units a step, and
# 257x456x520 with tiles of 128 x 256, three units a step, where the 4 early steps fill the ring. Both run with both
# layouts of B. These plans are first run without the tool and checked against the FP64 product.
# The default plan of 256x512x256 is four tiles of 128 x 128 for single blocks, cut and zeroed first, in pieces of 2
# steps, so a block asks early for fewer steps than K26_PRIME. In the default plan of 300x200x520 a tile has 4 steps,
# all asked early. 512x512x2304 on 4 clusters has cut tiles, steps with two items, sets of sums that are used again
# and stores that are spread out in time. 257x72x264 ends off the grid of tiles, with single blocks and with clusters.
#   MODAL_PROFILE=fallback uv run modal run cuda/k26/mrun.py --gpu "bash cuda/k26/run_san.sh" --tag san --gpu-timeout 340
cd /root
B=/root/runs/k26/bin
S=$(command -v compute-sanitizer || ls /usr/local/cuda*/bin/compute-sanitizer 2>/dev/null | head -1)
if [ -z "$S" ]; then echo "compute-sanitizer is not in the image"; exit 1; fi
$S --version 2>&1 | head -2
echo "== the plans with 4 early steps, without the tool, checked against the FP64 product"
for layout in nn nt; do
  timeout -k 2 30 $B/bench run $layout 300x448x520,257x456x520 k26:sg1:cl4,k26:sg1:tc256:cl2 rounds=1 ms=15 before=1 after=1 2>&1 \
    | grep -E "^check after|ALL CHECKS|rror|FAIL"
  echo "exit ${PIPESTATUS[0]} (bench run $layout) at $SECONDS s"
done
one() {
  local limit=$1 tool=$2; shift 2
  if [ $SECONDS -gt 300 ]; then echo "skipped, out of time ($tool $*)"; return; fi
  echo "== $tool: bench loop $*"
  timeout -k 2 $limit $S --tool $tool --error-exitcode 9 --print-limit 5 $B/bench loop "$@" 2>&1 | grep -vE "^device" | tail -8 | cut -c1-300
  echo "exit ${PIPESTATUS[0]} at $SECONDS s"
}
one 40 memcheck nn 300x448x520 k26:sg1:cl4 2
one 40 memcheck nt 257x456x520 k26:sg1:tc256:cl2 2
one 40 memcheck nn 257x456x520 k26:sg1:tc256:cl2 2
one 40 memcheck nt 300x448x520 k26:sg1:cl4 2
one 30 memcheck nn 512x512x2304 k26:sg0:cl4:d5 2
one 25 memcheck nn 256x512x256 k26 2
one 25 memcheck nn 300x200x520 k26 2
one 25 memcheck nt 257x72x264 k26:sg1:tc256 2
one 25 memcheck nt 257x72x264 k26:sg0 2
one 40 racecheck nn 300x448x520 k26:sg1:cl4 2
one 40 racecheck nt 257x456x520 k26:sg1:tc256:cl2 2
one 30 racecheck nn 256x512x256 k26 2
one 30 racecheck nn 512x512x2304 k26:sg0:cl4:d5 2
echo "san finished at $SECONDS s"
