"""DeepGEMM beside cuBLAS and kernel 26 on a B200, all timed by one Python program (dg_bench.py).

Run from the repo root with the secondary profile:

    MODAL_PROFILE=fallback uv run modal run cuda/k26/mrun_dg.py --build "bash cuda/k26/build_capi.sh" --tag dgbuild
    MODAL_PROFILE=fallback uv run modal run cuda/k26/mrun_dg.py --gpu "python3 cuda/k26/dg_bench.py quick" --tag dg1 --gpu-timeout 400

The image holds the CUDA toolkit, PyTorch and DeepGEMM at a fixed commit, built from source. DeepGEMM compiles a
kernel with nvcc at the first call for a new size. Its cache is kept on the runs volume as one archive
(dg/jit.tar), so that only the first run pays for a size. --build runs on CPU only and builds libk26.so, the C
interface of kernel 26 and of the two cuBLAS calls. The output of each step is saved under cuda/k26/out/<tag>.<step>.log.
The launch is refused when this month's metered cost is at or above --stop-usd.
"""

import pathlib
import subprocess
import time

import modal

ROOT = pathlib.Path(__file__).resolve().parents[2] if modal.is_local() else pathlib.Path("/root")
OUT = ROOT / "cuda" / "k26" / "out"
CUDA_VERSION = "13.5.0"
DG_COMMIT = "09e7d8e7edfb12b84042526bff814844b2c1dbbf"  # main on 2026-11-26, version 2.9.4
PATH = "/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

app = modal.App("ie-k26-dg")
vol = modal.Volume.from_name("inference-engineering-runs", create_if_missing=True, version=2)

image = (
    modal.Image.from_registry(f"nvidia/cuda:{CUDA_VERSION}-devel-ubuntu24.04", add_python="3.12")
    .entrypoint([])
    .apt_install("git", "g++", "libdw-dev")  # DeepJIT includes elfutils/libdwfl.h
    .pip_install("torch==2.15.0", "numpy", "packaging", "wheel", "setuptools")
    .env({"PYTHONUNBUFFERED": "1", "PATH": PATH, "CUDA_HOME": "/usr/local/cuda"})
    .run_commands(
        "git clone https://github.com/deepseek-ai/DeepGEMM.git /opt/DeepGEMM",
        f"cd /opt/DeepGEMM && git checkout {DG_COMMIT} && git submodule update --init --recursive",
        # the Python of the image names clang as its compiler, which the image does not have
        "cd /opt/DeepGEMM && CC=gcc CXX=g++ LDSHARED='gcc -shared' LDCXXSHARED='g++ -shared' python setup.py bdist_wheel "
        "> /tmp/dg_build.log 2>&1 || (tail -60 /tmp/dg_build.log; exit 1)",
        "cd /opt/DeepGEMM && pip install dist/*.whl && pip list 2>/dev/null | grep -iE 'torch|deep|nvidia-cublas|cuda'",
    )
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


@app.function(image=image, volumes={"/root/runs": vol}, gpu="B200", cpu=16, memory=32768, timeout=240, retries=0, max_containers=1)
def gpu_fn(cmd: str, limit: int, tag: str) -> str:
    # the cache of DeepGEMM's compiled kernels travels as one archive on the volume
    jit, tar = "/tmp/dg_jit", "/root/runs/dg/jit.tar"
    pre = f"mkdir -p {jit} /root/runs/dg; [ -f {tar} ] && tar -xf {tar} -C {jit}; export DG_JIT_CACHE_DIR={jit}; "
    try:
        return _sh(pre + cmd, limit, f"{tag}.gpu.log")
    finally:
        # also after a command that ran out of time, so that no compiled kernel is lost
        subprocess.run(f"tar -cf {tar}.new -C {jit} . && mv {tar}.new {tar}", shell=True, timeout=60)
        vol.commit()


@app.local_entrypoint()
def main(build: str = "", gpu: str = "", tag: str = "dg", gpu_timeout: int = 300, stop_usd: float = 18.0):
    metered = float(modal.Workspace.from_context().billing.summary().metered_cost)
    rate = float(dict(modal.Workspace.from_context().billing.rates())["gpu_hour_cost_b200"])
    print(f"[mrun] metered this month ${metered:.2f} | stop at ${stop_usd:.2f} | B200 ${rate:.2f}/h | "
          f"worst case for this GPU step ${rate * (gpu_timeout + 30) / 3600:.2f}", flush=True)
    if metered >= stop_usd:
        raise SystemExit("[mrun] stop line reached, nothing launched")
    OUT.mkdir(parents=True, exist_ok=True)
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
            text = call.get(timeout=gpu_timeout + 600)   # includes the wait for a B200 and the pull of the image
        except TimeoutError:
            call.cancel()
            raise SystemExit("[mrun] GPU step did not finish in time, cancelled")
        (OUT / f"{tag}.gpu.log").write_text(text)
