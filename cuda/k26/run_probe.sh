#!/bin/bash
# The probe, and where the cycles of a short launch of kernel 25's code go, with finer marks:
#   MODAL_PROFILE=fallback uv run modal run cuda/k26/mrun.py --gpu "bash cuda/k26/run_probe.sh" --tag probe --gpu-timeout 120
cd /root
B=/root/runs/k26/bin
nvidia-smi --query-gpu=name,power.limit,temperature.gpu --format=csv,noheader
timeout -k 2 60 $B/probe 2>&1
echo "exit $? (probe)"
echo "== where the cycles go"
tr() {
  timeout -k 2 20 $B/bench_trace trace $1 $2 $3 2>&1 | grep -E "^trace|^plan|rror"
}
tr nn 2048x512x2048 k26
tr nn 256x4096x256 k26
tr nn 1024x4096x1024 k26
tr nt 128x2048x7168 k26
echo "probe run finished"
