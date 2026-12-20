#!/usr/bin/env python3
"""One row for each size of the sweep, with the columns that the charts of the write-up use.

usage: rows_for_doc.py results/sweep.csv results/by_size.csv

The times and TFLOPS of cuBLAS are those of the cuBLAS call with the lower median time of a size (cublasGemmEx or
cublasLtMatmul). The speed of kernel 25 against cuBLAS is the time of cuBLAS divided by the time of kernel 25,
minus one, in percent. It comes from the ratio that summarize.py writes: the median over the rounds of the time of
kernel 25 over the time of the faster cuBLAS call in the same round. The low and high values are the lowest and the
highest round. Kernel 25 is the method k25:g2 (with the two lists of clusters from the probe of the L2 cache), and
"no probe" is the method k25.
"""
import csv
import sys


def family(layout, M, K, N):
    if layout == "nt":
        if N % 8:
            return "n_mod_4"
        return "linear_128" if M == 128 else "linear_4096"
    if M == K == N:
        return "cube"
    if M == 4096 and N == 4096:
        return "k_sweep"
    return "other"


def pct(ratio):
    return 100.0 * (1.0 / ratio - 1.0)


def main():
    src, dst = sys.argv[1], sys.argv[2]
    sizes = {}
    for r in csv.DictReader(open(src)):
        key = (r["layout"], int(r["M"]), int(r["K"]), int(r["N"]))
        sizes.setdefault(key, {})[r["method"]] = r
    out = []
    for (layout, M, K, N), m in sizes.items():
        base = min((m[x] for x in ("blas", "lt") if x in m), key=lambda r: float(r["median_us"]))
        g, p = m["k25:g2"], m["k25"]
        out.append({
            "family": family(layout, M, K, N),
            "size": f"{M} x {K} x {N}",
            "b_layout": "K x N" if layout == "nn" else "N x K",
            "M": M, "K": K, "N": N,
            "cublas_us": round(float(base["median_us"]), 3),
            "kernel25_us": round(float(g["median_us"]), 3),
            "cublas_tflops": round(float(base["tflops"]), 1),
            "kernel25_tflops": round(float(g["tflops"]), 1),
            "speed_pct": round(pct(float(g["time_over_cublas"])), 1),
            "speed_low_pct": round(pct(float(g["ratio_max"])), 1),
            "speed_high_pct": round(pct(float(g["ratio_min"])), 1),
            "speed_no_probe_pct": round(pct(float(p["time_over_cublas"])), 1),
        })
    order = ["cube", "k_sweep", "other", "linear_4096", "linear_128", "n_mod_4"]
    out.sort(key=lambda r: (order.index(r["family"]), r["cublas_us"]))
    with open(dst, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"wrote {dst}: {len(out)} sizes")


main()
