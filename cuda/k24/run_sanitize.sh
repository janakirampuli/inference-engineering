#!/bin/bash
# One launch of kernel 24's final setting under each tool of Compute Sanitizer, on one B200.
#   MODAL_PROFILE=fallback uv run modal run cuda/k24/mrun.py --gpu "bash cuda/k24/run_sanitize.sh" --tag sanitize --gpu-timeout 200
# bench loop does not start cuBLAS, and only kernels named bf16gemm_24 are checked, so the probe that finds the
# two groups of clusters runs as usual. The first call is the same launch without the tool, for its time.
cd /root
B=/root/runs/k24/bin
FIN=e2:chunk:ov:gap20:ru0:ga0:g2:st320:pc1300:df2:cy
echo "== loop without the sanitizer"
timeout 30 $B/bench loop $FIN 1 | grep -E "^layout: block|^loop|rror"
for tool in memcheck racecheck; do
  echo "== sanitizer $tool"
  timeout -k 2 60 compute-sanitizer --tool $tool --check-tensor-ops yes --kernel-name kns=bf16gemm_24 --launch-count 1 --error-exitcode 9 \
    $B/bench loop $FIN 1 2>&1 | grep -E "^layout: block|^loop|=========|rror|azard" | head -40
  echo "exit ${PIPESTATUS[0]}"
done
