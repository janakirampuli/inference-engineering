"""Turns the logs of the bench of kernel 25 into tables.

    python3 cuda/k25/summarize.py cuda/k25/out/tune2a.gpu.log [more logs]          prints a table for each size
    python3 cuda/k25/summarize.py --csv cuda/k25/results/sweep.csv LOG [LOG ...]   also writes one row per size and method

The bench prints one line for every timed sample:
    csv,layout,M,K,N,method,round,us,host_us,clock,watts,count
A sample is `count` launches in a row, and `us` is the time of one of them. In a round every method of a size is
sampled once, in a random order. The ratio of a method is its time over the time of the faster of cublasGemmEx (blas)
and cublasLtMatmul (lt) in the same round, so a ratio below 1 means the method is faster than cuBLAS.
"""

import statistics
import sys
from collections import defaultdict

CUBLAS = ("blas", "lt")


def read(paths):
    """{(layout, M, K, N): {method: {round: (us, clock, watts)}}}, in the order of the logs.

    A size that is in several logs is taken from the last log that has it, with all its methods, so that a size
    can be measured again without mixing the rounds of two runs."""
    out = {}
    for path in paths:
        here = set()  # the sizes of this log
        with open(path) as f:
            for line in f:
                if not line.startswith("csv,"):
                    continue
                p = line.strip().split(",")
                key = (p[1], int(p[2]), int(p[3]), int(p[4]))
                if key not in here:
                    here.add(key)
                    out[key] = {}
                out[key].setdefault(p[5], {})[int(p[6])] = (float(p[7]), float(p[9]), float(p[10]))
    return out


def summary(samples):
    """One dict per method of a size: median time, and the ratio to the faster cuBLAS call of the same round."""
    rounds = sorted(set.intersection(*(set(v) for v in samples.values())))
    base = [m for m in CUBLAS if m in samples]
    rows = []
    for method, v in samples.items():
        us = [v[r][0] for r in rounds]
        ratio = [v[r][0] / min(samples[b][r][0] for b in base) for r in rounds] if base else []
        rows.append({
            "method": method,
            "us": statistics.median(us),
            "ratio": statistics.median(ratio) if ratio else float("nan"),
            "ratio_min": min(ratio) if ratio else float("nan"),
            "ratio_max": max(ratio) if ratio else float("nan"),
            "clock": statistics.median(v[r][1] for r in rounds),
            "watts": statistics.median(v[r][2] for r in rounds),
            "rounds": len(rounds),
        })
    return rows


def main():
    args = sys.argv[1:]
    csv_path = None
    if args and args[0] == "--csv":
        csv_path, args = args[1], args[2:]
    data = read(args)
    lines = ["layout,M,K,N,method,median_us,tflops,time_over_cublas,ratio_min,ratio_max,clock_mhz,watts,rounds"]
    for (layout, M, K, N), samples in data.items():
        rows = summary(samples)
        print(f"{layout} {M}x{K}x{N}")
        for r in rows:
            tflops = 2.0 * M * K * N / r["us"] / 1e6
            print(f"  {r['method']:<34} {r['us']:10.3f} us {tflops:6.0f} TFLOPS  {r['ratio']:.4f} "
                  f"({r['ratio_min']:.4f} to {r['ratio_max']:.4f})  {r['clock']:4.0f} MHz {r['watts']:4.0f} W")
            lines.append(f"{layout},{M},{K},{N},{r['method']},{r['us']:.4f},{tflops:.1f},{r['ratio']:.4f},{r['ratio_min']:.4f},"
                         f"{r['ratio_max']:.4f},{r['clock']:.0f},{r['watts']:.0f},{r['rounds']}")
    if csv_path:
        with open(csv_path, "w") as f:
            f.write("\n".join(lines) + "\n")
        print(f"wrote {csv_path}: {len(lines) - 1} rows")


if __name__ == "__main__":
    main()
