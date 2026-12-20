"""Reads the lines of a log of dg_bench.py and writes one row for each size and way of timing.

    python3 cuda/k26/dg_table.py cuda/k26/out/dg6.gpu.log [cuda/k26/results/three_way.csv [cuda/k26/results/three_way_chart.csv]]

The third file has the rows of the charts: one row for each size, timed on the device with L2 flushed before every call.

cuBLAS is one of cublasGemmEx (blas) and cublasLtMatmul with its fastest plan (lt). It is picked once for each size and
way of timing: lt if the median over the rounds of the time of blas over the time of lt in the same round is 1 or more,
else blas. A log of calls in a row has no rounds, and there the pick is by the median of the rows.

The first file has two kinds of figures for dev and devf:
  - cublas_us, lt_us, blas_us, k26_us, dg_us, dglt_us and the columns that end in _vs_cublas or _vs_dg come from the
    median of the 90 calls of each method.
  - The columns that end in _rounds come from the 15 rounds. In a round every method has 6 calls. cublas_rounds_us is
    the median over the rounds of the time of cuBLAS, and k26_vs_cublas_rounds is the median over the rounds of the
    time of kernel 26 over the time of cuBLAS in the same round. k26_rounds_min and k26_rounds_max are the smallest
    and the largest of those 15 figures, and k26_rounds_under_1 says in how many rounds kernel 26 was the faster one.
    When the power limit moves the clock between two speeds while a size is timed, the methods can have their median
    call at different speeds, and only the figures from the rounds compare the methods at the same speed.
  - k26_vs_blas_rounds and dg_vs_blas_rounds compare with cublasGemmEx alone, which a caller gets who does not try
    the plans of cuBLASLt.
  - fastest names the kernel whose time is more than 1% below the times of both others, and says tie if there is none.
The charts use the figures from the rounds: cublas_us of the third file is cublas_rounds_us, and k26_us and dg_us are
that time multiplied by k26_vs_cublas_rounds and dg_vs_cublas_rounds. On a size where the clock moved, those times are
a mix of two speeds, and only their quotients compare the kernels.
"""
import csv
import statistics
import sys
from collections import OrderedDict

TIE = 1.01          # the fastest kernel must be more than 1% ahead of the next one to be named
FULL_CLOCK = 1950   # MHz: a read at or above it counts as the full clock (the reads are 1,957 or 1,965 then)


def family(layout, M, K, N):
    if layout == "nt":
        return "linear M=%d" % M
    if M == K == N:
        return "cubes" if M >= 1024 else "small"
    if M == 4096 and N == 4096:
        return "4096 x K x 4096"
    if M * N <= 1024 * 4096 and K <= 1024 and max(M, N) <= 4096 and (M, K, N) not in ((1024, 256, 1896), (1000, 512, 1896), (1001, 1008, 1000), (2048, 512, 2048)):
        return "small"
    return "shapes"


def fastest(kc, dc):
    """The kernel with the lowest time, if the next one takes more than 1% longer. Times are over the time of cuBLAS."""
    t = sorted([(1.0, "cublas"), (kc, "k26"), (dc, "dg")])
    return t[0][1] if t[1][0] / t[0][0] > TIE else "tie"


def read(path):
    rows, rounds, clocks, plans = OrderedDict(), {}, {}, {}
    for line in open(path):
        if line.startswith("dgcsv,"):
            _, layout, M, K, N, name, regime, med, mean, mn, n, per_call, clock = line.strip().split(",")
            key = (layout, int(M), int(K), int(N), regime)
            rows.setdefault(key, {})[name] = (float(med), float(mean), float(mn), int(per_call), int(clock))
        elif line.startswith("dgr,"):
            f = line.strip().split(",")
            key = (f[1], int(f[2]), int(f[3]), int(f[4]), f[6])
            rounds.setdefault(key, {})[f[5]] = [float(v) for v in f[11].split()]
            clocks[key] = (int(f[7]), int(f[8]))
        elif line.startswith("lt ") and ": plan " in line:
            # lt nn 4096x4096x4096 devf: plan 3 of 8, ...   (with tune=1)   or   lt nn 4096x4096x4096: plan 3 of 8   (row)
            head, rest = line.split(": plan ", 1)
            w = head.split()
            M, K, N = (int(v) for v in w[2].split("x"))
            if rest.split()[0].isdigit():
                plans[(w[1], M, K, N, w[3] if len(w) > 3 else "row")] = int(rest.split()[0])
    return rows, rounds, clocks, plans


def table(path):
    rows, rounds, clocks, plans = read(path)
    out = []
    for key, m in rows.items():
        layout, M, K, N, regime = key
        rd = rounds.get(key, {})
        n = len(rd.get("k26", []))
        whole = n > 0 and all(len(rd.get(x, [])) == n for x in ("lt", "blas", "k26", "dg"))
        ratios = lambda a, b: [v / w for v, w in zip(rd[a], rd[b])]
        mid = lambda v: round(statistics.median(v), 4)
        if whole:
            cub = "lt" if statistics.median(ratios("blas", "lt")) >= 1 else "blas"
        else:
            cub = min((m[x][0], x) for x in ("lt", "blas") if x in m)[1]
        r = OrderedDict(family=family(layout, M, K, N), layout=layout, M=M, K=K, N=N, regime=regime)
        r["cublas_us"] = m[cub][0]
        r["cublas_from"] = cub
        for x in ("lt", "blas", "k26", "dg", "dglt"):
            r[x + "_us"] = m[x][0] if x in m else ""
        r["k26_vs_cublas"] = round(m["k26"][0] / m[cub][0], 4) if "k26" in m else ""
        r["dg_vs_cublas"] = round(m["dg"][0] / m[cub][0], 4) if "dg" in m else ""
        r["k26_vs_dg"] = round(m["k26"][0] / m["dg"][0], 4) if "k26" in m and "dg" in m else ""
        r["clock_min"] = min(v[4] for v in m.values())
        r["kernels_cublas"] = m[cub][3]
        # the figures from the rounds
        kc, dc = (ratios("k26", cub), ratios("dg", cub)) if whole else ([], [])
        r["rounds"] = n if whole else ""
        r["cublas_rounds_us"] = round(statistics.median(rd[cub]), 3) if whole else ""
        r["k26_vs_cublas_rounds"] = mid(kc) if whole else ""
        r["k26_rounds_min"] = round(min(kc), 4) if whole else ""
        r["k26_rounds_max"] = round(max(kc), 4) if whole else ""
        r["k26_rounds_under_1"] = sum(1 for v in kc if v < 1) if whole else ""
        r["dg_vs_cublas_rounds"] = mid(dc) if whole else ""
        r["dg_rounds_min"] = round(min(dc), 4) if whole else ""
        r["dg_rounds_max"] = round(max(dc), 4) if whole else ""
        r["dg_rounds_under_1"] = sum(1 for v in dc if v < 1) if whole else ""
        r["k26_vs_dg_rounds"] = mid(ratios("k26", "dg")) if whole else ""
        r["k26_vs_blas_rounds"] = mid(ratios("k26", "blas")) if whole else ""
        r["dg_vs_blas_rounds"] = mid(ratios("dg", "blas")) if whole else ""
        r["blas_vs_lt_rounds"] = mid(ratios("blas", "lt")) if whole else ""
        r["fastest"] = fastest(r["k26_vs_cublas_rounds"], r["dg_vs_cublas_rounds"]) if whole else fastest(r["k26_vs_cublas"], r["dg_vs_cublas"])
        r["clock_before"], r["clock_after"] = clocks.get(key, ("", ""))
        r["lt_plan"] = plans.get(key, "")
        out.append(r)
    return out


def main():
    out = table(sys.argv[1])
    if len(sys.argv) > 2:
        with open(sys.argv[2], "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
            w.writeheader()
            w.writerows(out)
    if len(sys.argv) > 3:
        # the rows of the charts: device time with L2 flushed before every call, and only the columns that the charts use
        keys = {"linear M=128": "linear_128", "linear M=4096": "linear_4096", "cubes": "cubes", "4096 x K x 4096": "k4096", "shapes": "shapes", "small": "small"}
        with open(sys.argv[3], "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["family", "size", "M", "K", "N", "cublas_us", "k26_us", "dg_us"])
            for r in out:
                if r["regime"] == "devf":
                    c = r["cublas_rounds_us"]
                    w.writerow([keys[r["family"]], f"{r['M']} x {r['K']} x {r['N']}", r["M"], r["K"], r["N"], c,
                                round(c * r["k26_vs_cublas_rounds"], 3), round(c * r["dg_vs_cublas_rounds"], 3)])
    names = (("k26", "k26"), ("cublas", "cuBLAS"), ("dg", "DeepGEMM"), ("tie", "none by more than 1%"))
    count = lambda f: ", ".join(f"{label} {sum(1 for r in f if r['fastest'] == k)}" for k, label in names)
    for regime in ("devf", "dev", "row"):
        sel = [r for r in out if r["regime"] == regime]
        if not sel:
            continue
        by_rounds = all(r["rounds"] != "" for r in sel)
        kc, dc, kd = ("k26_vs_cublas_rounds", "dg_vs_cublas_rounds", "k26_vs_dg_rounds") if by_rounds else ("k26_vs_cublas", "dg_vs_cublas", "k26_vs_dg")
        tc = "cublas_rounds_us" if by_rounds else "cublas_us"
        print(f"\n== {regime}: time of cuBLAS in microseconds, and time of kernel 26 and of DeepGEMM over the time of cuBLAS, "
              f"{'from the rounds' if by_rounds else 'from the medians of the rows'}")
        print(f"{'family':16s} {'size (M x K x N)':22s} {'cuBLAS':>9s} {'k26/cub':>8s} {'dg/cub':>8s} {'k26/dg':>8s} {'fastest':>7s}"
              + ("  | k26/cub over the rounds: min, max, rounds under 1 | k26 and dg over cublasGemmEx | cuBLAS, plan of lt, clock before and after" if by_rounds else ""))
        for r in sel:
            size = f"{r['layout']} {r['M']}x{r['K']}x{r['N']}"
            more = ""
            if by_rounds:
                moved = min(r["clock_before"], r["clock_after"]) < FULL_CLOCK
                more = (f"  | {r['k26_rounds_min']:.3f} {r['k26_rounds_max']:.3f} {r['k26_rounds_under_1']:2d} of {r['rounds']} | "
                        f"{r['k26_vs_blas_rounds']:.3f} {r['dg_vs_blas_rounds']:.3f} | {r['cublas_from']:4s} {str(r['lt_plan']):>1s} "
                        f"{r['clock_before']} {r['clock_after']}{'  clock moved' if moved else ''}")
            print(f"{r['family']:16s} {size:22s} {r[tc]:9.2f} {r[kc]:8.3f} {r[dc]:8.3f} {r[kd]:8.3f} {r['fastest']:>7s}{more}")
        gm = lambda f, k: statistics.geometric_mean([r[k] for r in f])
        for fam in OrderedDict.fromkeys(r["family"] for r in sel):
            f = [r for r in sel if r["family"] == fam]
            print(f"   {fam:16s} {len(f):3d} sizes: geometric mean k26/cuBLAS {gm(f, kc):.3f}, DeepGEMM/cuBLAS {gm(f, dc):.3f}, k26/DeepGEMM {gm(f, kd):.3f}"
                  f" | fastest: {count(f)}")
        print(f"   {'all':16s} {len(sel):3d} sizes: fastest: {count(sel)}")
        for label, lo, hi in (("cuBLAS under 10 µs", 0, 10), ("cuBLAS 10 to 60 µs", 10, 60), ("cuBLAS 60 µs and longer", 60, 1e12)):
            f = [r for r in sel if lo <= r[tc] < hi]
            if f:
                print(f"   {label:24s} {len(f):3d} sizes: fastest: {count(f)} | geometric mean k26/cuBLAS {gm(f, kc):.3f}, DeepGEMM/cuBLAS {gm(f, dc):.3f}")
        if by_rounds:
            moved = [r for r in sel if min(r["clock_before"], r["clock_after"]) < FULL_CLOCK]
            print(f"   the clock read {FULL_CLOCK} MHz or more before and after the timed pass on {len(sel) - len(moved)} of {len(sel)} sizes")
            ahead = [r for r in sel if r[kc] < 1]
            ex = [r for r in sel if r["k26_vs_blas_rounds"] < 1]
            print(f"   kernel 26 takes less time than cuBLAS on {len(ahead)} sizes and less time than cublasGemmEx alone on {len(ex)} sizes")
            print(f"   cublasGemmEx takes more than 3% longer than lt with its fastest plan on {sum(1 for r in sel if r['blas_vs_lt_rounds'] > 1.03)} sizes, "
                  f"at most {max(r['blas_vs_lt_rounds'] for r in sel):.3f} times as long")


if __name__ == "__main__":
    main()
