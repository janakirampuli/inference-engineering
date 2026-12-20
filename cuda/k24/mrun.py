"""Kernel 24: compile on a CPU container, run only the prebuilt binary on a B200.

Run from the repo root with the secondary profile:

    MODAL_PROFILE=fallback uv run modal run cuda/k24/mrun.py --build "bash cuda/k24/build.sh" --tag build
    MODAL_PROFILE=fallback uv run modal run cuda/k24/mrun.py --gpu "bash cuda/k24/run_confirm.sh" --tag confirm --gpu-timeout 235

--build runs on CPU only (cheap). --gpu runs on one B200 with a hard timeout. Either can be left out.
Binaries go to /root/runs/k24/bin on the runs volume, which both containers mount.
The output of each step is saved under cuda/k24/out/<tag>.<step>.log.
The launch is refused when this month's metered cost is at or above --stop-usd.
"""

import pathlib
import subprocess
import time

import modal

# inside the container this file is /root/mrun.py, and the folders below are already mounted under /root
ROOT = pathlib.Path(__file__).resolve().parents[2] if modal.is_local() else pathlib.Path("/root")
OUT = ROOT / "cuda" / "k24" / "out"
CUDA_VERSION = "13.5.0"
PATH = "/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

app = modal.App("ie-k24")
vol = modal.Volume.from_name("inference-engineering-runs", create_if_missing=True, version=2)

image = (
    modal.Image.from_registry(f"nvidia/cuda:{CUDA_VERSION}-devel-ubuntu24.04", add_python="3.12")
    .entrypoint([])
    .apt_install("cuda-nsight-compute-13-5")
    .env({"PYTHONUNBUFFERED": "1", "PATH": PATH})
    .workdir("/root")
    .add_local_dir(str(ROOT / "cuda"), "/root/cuda", ignore=["*.txt", "**/__pycache__", "*.pyc", "k24/out", "k24/results"])
)


def _sh(cmd: str, limit: int) -> str:
    """Run cmd, echo its output live, and return it. Kills it after `limit` seconds."""
    t0 = time.time()
    lines = []
    p = subprocess.Popen(["timeout", "-k", "5", str(limit), "bash", "-c", cmd], cwd="/root", stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    rc = p.wait()
    tail = f"[mrun] exit {rc} after {time.time() - t0:.1f} s\n"
    print(tail, end="", flush=True)
    lines.append(tail)
    return "".join(lines)


@app.function(image=image, volumes={"/root/runs": vol}, cpu=8, memory=16384, timeout=1200)
def build_fn(cmd: str) -> str:
    try:
        return _sh(cmd, 1100)
    finally:
        vol.commit()


@app.function(image=image, volumes={"/root/runs": vol}, gpu="B200", cpu=2, memory=8192, timeout=240, retries=0, max_containers=1)
def gpu_fn(cmd: str, limit: int) -> str:
    try:
        return _sh(cmd, limit)
    finally:
        vol.commit()


@app.local_entrypoint()
def main(build: str = "", gpu: str = "", tag: str = "run", gpu_timeout: int = 150, stop_usd: float = 18.0):
    metered = float(modal.Workspace.from_context().billing.summary().metered_cost)
    rate = float(dict(modal.Workspace.from_context().billing.rates())["gpu_hour_cost_b200"])
    print(f"[mrun] metered this month ${metered:.2f} | stop at ${stop_usd:.2f} | B200 ${rate:.2f}/h | "
          f"worst case for this GPU step ${rate * (gpu_timeout + 30) / 3600:.2f}", flush=True)
    if metered >= stop_usd:
        raise SystemExit("[mrun] stop line reached, nothing launched")
    OUT.mkdir(parents=True, exist_ok=True)
    # spawn and wait with a local deadline, so a container that never starts cannot keep the app alive
    if build:
        call = build_fn.spawn(build)
        try:
            text = call.get(timeout=1260)
        except TimeoutError:
            call.cancel()
            raise SystemExit("[mrun] build step did not finish in time, cancelled")
        (OUT / f"{tag}.build.log").write_text(text)
        if "[mrun] exit 0 " not in text:
            raise SystemExit("[mrun] build failed, GPU step skipped")
    if gpu:
        call = gpu_fn.with_options(timeout=gpu_timeout + 30).spawn(gpu, gpu_timeout)
        try:
            text = call.get(timeout=gpu_timeout + 240)   # includes the wait for a B200 and the image pull
        except TimeoutError:
            call.cancel()
            raise SystemExit("[mrun] GPU step did not finish in time, cancelled")
        (OUT / f"{tag}.gpu.log").write_text(text)
