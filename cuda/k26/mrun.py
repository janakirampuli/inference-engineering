"""Kernel 26: compile on a CPU container, run only the prebuilt binary on a B200.

Run from the repo root with the secondary profile:

    MODAL_PROFILE=fallback uv run modal run cuda/k26/mrun.py --build "bash cuda/k26/build.sh" --tag build
    MODAL_PROFILE=fallback uv run modal run cuda/k26/mrun.py --gpu "bash cuda/k26/run_edge.sh" --tag edge --gpu-timeout 235

--build runs on CPU only (cheap). --gpu runs on one B200 with a hard timeout. Either can be left out.
Binaries go to /root/runs/k26/bin on the runs volume, which both containers mount.
The output of each step is saved under cuda/k26/out/<tag>.<step>.log. The container also writes it to
k26/logs/<tag>.<step>.log on the volume, so a run whose client lost its connection can still be read:

    MODAL_PROFILE=fallback uv run modal volume get inference-engineering-runs k26/logs/<tag>.gpu.log cuda/k26/out/

The launch is refused when this month's metered cost is at or above --stop-usd.
"""

import pathlib
import subprocess
import time

import modal

# inside the container this file is /root/mrun.py, and the folders below are already mounted under /root
ROOT = pathlib.Path(__file__).resolve().parents[2] if modal.is_local() else pathlib.Path("/root")
OUT = ROOT / "cuda" / "k26" / "out"
CUDA_VERSION = "13.5.0"
PATH = "/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

app = modal.App("ie-k26")
vol = modal.Volume.from_name("inference-engineering-runs", create_if_missing=True, version=2)

image = (
    modal.Image.from_registry(f"nvidia/cuda:{CUDA_VERSION}-devel-ubuntu24.04", add_python="3.12")
    .entrypoint([])
    .apt_install("cuda-nsight-compute-13-5")
    .env({"PYTHONUNBUFFERED": "1", "PATH": PATH})
    .workdir("/root")
    .add_local_dir(str(ROOT / "cuda"), "/root/cuda", ignore=["*.txt", "**/__pycache__", "*.pyc", "k24/out", "k24/results", "k25/out", "k25/results", "k26/out", "k26/results"])
)


def _sh(cmd: str, limit: int, log: str) -> str:
    """Run cmd, echo its output live, write it to the file `log` on the volume, and return it. Kills cmd after `limit` seconds."""
    t0 = time.time()
    lines = []
    path = pathlib.Path("/root/runs/k26/logs") / log
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        p = subprocess.Popen(["timeout", "-k", "5", str(limit), "bash", "-c", cmd], cwd="/root", stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            print(line, end="", flush=True)
            f.write(line)
            f.flush()
            lines.append(line)
        rc = p.wait()
        tail = f"[mrun] exit {rc} after {time.time() - t0:.1f} s\n"
        print(tail, end="", flush=True)
        f.write(tail)
        lines.append(tail)
    return "".join(lines)


@app.function(image=image, volumes={"/root/runs": vol}, cpu=8, memory=16384, timeout=1200)
def build_fn(cmd: str, tag: str) -> str:
    try:
        return _sh(cmd, 1100, f"{tag}.build.log")
    finally:
        vol.commit()


@app.function(image=image, volumes={"/root/runs": vol}, gpu="B200", cpu=2, memory=8192, timeout=240, retries=0, max_containers=1)
def gpu_fn(cmd: str, limit: int, tag: str) -> str:
    try:
        return _sh(cmd, limit, f"{tag}.gpu.log")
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
        call = build_fn.spawn(build, tag)
        try:
            text = call.get(timeout=1260)
        except TimeoutError:
            call.cancel()
            raise SystemExit("[mrun] build step did not finish in time, cancelled")
        (OUT / f"{tag}.build.log").write_text(text)
        if "[mrun] exit 0 " not in text:
            raise SystemExit("[mrun] build failed, GPU step skipped")
    if gpu:
        call = gpu_fn.with_options(timeout=gpu_timeout + 30).spawn(gpu, gpu_timeout, tag)
        try:
            text = call.get(timeout=gpu_timeout + 240)   # includes the wait for a B200 and the image pull
        except TimeoutError:
            call.cancel()
            raise SystemExit("[mrun] GPU step did not finish in time, cancelled")
        (OUT / f"{tag}.gpu.log").write_text(text)
