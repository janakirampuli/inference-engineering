"""Checks the times of a log of dg_bench.py before they go into a table or a chart.

    python3 cuda/k26/dg_gate.py cuda/k26/out/dg6.gpu.log [regime=devf] [limit=3] [share=0.86]

The tables and charts compare the kernels round by round (dg_table.py). The script reads the same figures and applies
two checks to each size:

  - Where the clock of the GPU read less than 1,950 MHz before or after the timed pass, the rounds ran at two speeds.
    The figure from the rounds must then lie within `limit` percent of the figure from the fastest calls (the fastest
    call of the kernel over the fastest call of cuBLAS), which compares the two at the higher speed.
  - Where a kernel takes less time than cuBLAS by the median of the rounds, it must take less time in at least `share`
    of the rounds (13 of 15). A lead that fails the check is printed as not established.

A size where the clock was steady and the fastest call disagrees with the rounds is printed with a note and is not a
failure: there the calls of one kernel spread more widely than the calls of the other, and its fastest call is not a
typical one. The line shows the middle half of the calls of each (p75 - p25 over the median) for that reason.

The script also says how many kernels the profiler counted for a call of kernel 26 and of DeepGEMM, which must be one.
A second kernel there would be a kernel of the cache flush that was taken for a part of the call.
"""
import math
import statistics
import sys


def main():
    path = sys.argv[1]
    opt = {"regime": "devf", "limit": "3", "share": "0.86"}
    for a in sys.argv[2:]:
        k, _, v = a.partition("=")
        opt[k] = v
    regime, limit, share = opt["regime"], float(opt["limit"]), float(opt["share"])
    med, mn, rounds, clocks, order, per_call, quart = {}, {}, {}, {}, [], {}, {}
    for line in open(path):
        f = line.strip().split(",")
        if f[0] not in ("dgcsv", "dgr") or f[6] != regime:
            continue
        size, name = (f[1], int(f[2]), int(f[3]), int(f[4])), f[5]
        if f[0] == "dgcsv":
            if size not in order:
                order.append(size)
            med[size, name], mn[size, name] = float(f[7]), float(f[9])
            per_call.setdefault(name, set()).add(int(f[11]))
        else:
            clocks[size] = (int(f[7]), int(f[8]))
            quart[size, name] = (float(f[9]), float(f[10]))
            rounds[size, name] = [float(v) for v in f[11].split()]
    failed, weak, wide = [], [], []
    print(f"{regime}: time over the time of cuBLAS from the rounds (smallest and largest round, rounds under 1) and from the fastest calls | "
          f"middle half of the calls over the median, in percent, for cuBLAS, kernel 26, DeepGEMM | clock before and after")
    for size in order:
        label = f"{size[0]} {size[1]:>5}x{size[2]:>5}x{size[3]:>5}"
        n = len(rounds.get((size, "k26"), []))
        if n == 0 or any(len(rounds.get((size, x), [])) != n for x in ("lt", "blas")):
            print(f"{label}: no rounds for lt, blas or kernel 26")
            failed.append((size, "no rounds"))
            continue
        cub = "lt" if statistics.median(b / a for a, b in zip(rounds[size, "lt"], rounds[size, "blas"])) >= 1 else "blas"
        c0, c1 = clocks[size]
        moved = min(c0, c1) < 1950
        cells, notes = [], []
        for name, word in (("k26", "kernel 26"), ("dg", "DeepGEMM")):
            if len(rounds.get((size, name), [])) != n:
                cells.append(f"{name} has no times")
                continue
            r = [a / b for a, b in zip(rounds[size, name], rounds[size, cub])]
            fig, low = statistics.median(r), mn[size, name] / mn[size, cub]
            under = sum(1 for v in r if v < 1)
            off = abs(fig / low - 1) * 100
            cells.append(f"{name} {fig:.3f} ({min(r):.3f} {max(r):.3f}, {under:2d}) min {low:.3f}")
            if moved and off > limit:
                notes.append(f"{word}: the rounds and the fastest calls are {off:.1f}% apart with a moving clock")
                failed.append((size, notes[-1]))
            elif off > limit:
                notes.append(f"{word}: fastest calls {off:.1f}% from the rounds, clock steady")
                wide.append(size)
            if fig < 1 and under < math.ceil(share * n):
                notes.append(f"{word}: lead in {under} of {n} rounds, not established")
                weak.append((size, word))
        spread = " ".join(f"{(quart[size, x][1] - quart[size, x][0]) / med[size, x] * 100:4.1f}" if (size, x) in quart else "   ?" for x in (cub, "k26", "dg"))
        print(f"{label} cuBLAS={cub:<4} {statistics.median(rounds[size, cub]):8.2f} | {' | '.join(cells)} | {spread} | {c0} {c1}"
              + (" moved" if moved else "") + ("   <-- " + "; ".join(notes) if notes else ""))
    bad = sorted(set(s for s, _ in failed), key=order.index)
    print(f"{len(order) - len(bad)} of {len(order)} sizes pass: the clock moved on {sum(1 for s in order if s in clocks and min(clocks[s]) < 1950)} sizes, "
          f"and the rounds lie within {limit:g}% of the fastest calls on all but {len(bad)} of them")
    print(f"leads that are not established (under {math.ceil(share * 15)} of 15 rounds): " + (", ".join(f"{w} at {s[0]} {s[1]}x{s[2]}x{s[3]}" for s, w in weak) or "none"))
    print(f"sizes with a steady clock where the fastest calls lie more than {limit:g}% from the rounds: {len(sorted(set(wide), key=order.index))}")
    print("kernels in a call: " + ", ".join(f"{name} {sorted(v)}" for name, v in per_call.items()))
    if per_call.get("k26", {1}) != {1} or per_call.get("dg", {1}) != {1}:
        print("  kernel 26 or DeepGEMM has a call with more than one kernel: the times are not to be used")
        return 1
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
