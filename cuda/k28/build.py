"""Compile selected DeepGEMM specializations on a CPU container with local header patches."""
from concurrent.futures import ThreadPoolExecutor
import importlib.util
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

root = Path("/root/runs/k28")
cache = root / "base"
include = Path(importlib.util.find_spec("deep_gemm").origin).parent / "include"
name, keys, *patches = sys.argv[1:]
out = root / name
out.mkdir(exist_ok=False, parents=True)
if not cache.exists():
    cache.mkdir()
    with tarfile.open(root.parent / "dg/jit.tar") as f:
        f.extractall(cache, filter="data")
shutil.copytree(include / "deep_gemm", out / "deep_gemm")
for patch in patches:
    subprocess.run(["git", "apply", str(Path(patch).resolve())], cwd=out, check=True)


def compile_one(row):
    source, stem = row
    cubin = out / (stem + ".cubin")
    if name == "stock":
        shutil.copyfile(source.with_suffix(".cubin"), cubin)
        return
    subprocess.run([
        "nvcc", str(source), "--cubin", "-o", str(cubin), "-arch=sm_100f", "-O3",
        "--compiler-options=-O3", "--ptxas-options=--register-usage-level=10,-v",
        "-std=c++20", "--compiler-options=-fPIC", "--compiler-options=-fconcepts",
        "--expt-relaxed-constexpr", "--expt-extended-lambda",
        "--diag-suppress=39,161,174,177,186,940",
        "--compiler-options=-Wno-deprecated-declarations,-Wno-abi",
        "-I", str(out), "-I", str(include)
    ], check=True)
    for path in (source.with_suffix(".cubin"), cubin):
        sass = subprocess.check_output(["cuobjdump", "-sass", path], text=True)
        print(stem, "original" if path != cubin else name,
              {op: sass.count(op) for op in ["LDTM", "LDTM.32", "UTMASTG", "BAR.SYNC", "STS.128"]},
              flush=True)
    shutil.copyfile(source, cubin.with_suffix(".cu"))


jobs = []
for f in sorted((cache / "cache").glob("sm100_bf16_gemm.*/kernel.cu")):
    fields = f.read_text().split("sm100_bf16_gemm_impl<")[1].split(">);")[0].split(",")
    a, b, m, n, k, bm, bn, *rest = [arg.strip() for arg in fields]
    key = ("nt" if b.endswith("::K") else "nn") + n + "x" + k
    if key in keys.split(",") and "epilogue::operators::Identity" in fields[-3]:
        jobs.append((f, f"{key}-{bm}x{bn}"))
assert jobs and len(set(stem for _, stem in jobs)) == len(jobs)
print("Compiling", [stem for _, stem in jobs], flush=True)
with ThreadPoolExecutor(6) as pool:
    list(pool.map(compile_one, jobs))
