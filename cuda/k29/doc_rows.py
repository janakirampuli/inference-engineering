"""Write the rows of the kernel 27, 28, 32, 35 and 37 charts in the Claude doc from the raw round lines of the profiler logs.

    python3 cuda/k29/doc_rows.py

cuda/k29/results/doc_k27.csv   64 sizes, from cuda/k27/results/k27_final.gpu.log
cuda/k29/results/doc_k28.csv   19 sizes, from cuda/k28/results/k28_validated.gpu.log
cuda/k29/results/doc_k32.csv   64 sizes, from the jobs in JOBS32. A later job replaces an earlier one for the same size
cuda/k29/results/doc_k35.csv   64 sizes, the rows of kernel 32 with the sizes that the jobs in JOBS35 timed again.
                               gain_pct compares a new path with the kernel before it in the same rounds
cuda/k29/results/doc_k37.csv   64 sizes, from the jobs in JOBS36 and JOBS37. The jobs of kernel 36 timed every size with
                               kernel 35 in the same rounds. Kernel 37 has rounds of its own on 5 sizes, and on the other
                               59 its row is the row of kernel 36

Only the pass with the L2 cache emptied before every call is used (devf). cuBLAS is the faster of cublasGemmEx and
cublasLtMatmul in each round. A percentage is the median over the 15 rounds of (time of cuBLAS / time of the kernel)
minus 1, so +10 means that the kernel computes 10% more products per second than cuBLAS.
"""
import csv
import math
import pathlib
import re
import statistics as st

ROOT = pathlib.Path(__file__).resolve().parents[2]
PATHS = {0: "kernel 26", 1: "128 x 32 tiles", 2: "128 x 64 tiles", 3: "256 x 144 tiles", 4: "256 x 128 tiles", 5: "half tiles, host plan", 6: "half tiles, short K"}
PATHS28 = {0: "kernel 27", 1: "128 x 16 tiles", 2: "128 x 32 tiles", 3: "128 x 192 tiles", 4: "128 x 224 tiles"}

# The 64 sizes of kernel 32. Sizes that kernel 32 did not change keep their rounds from the jobs of kernel 31
JOBS32 = [("cuda/k31/results/k31_verify.gpu.log", "k31"), ("cuda/k31/results/k31_rest.gpu.log", "k31"),
          ("cuda/k31/results/k31_edge.gpu.log", "k31"), ("cuda/k31/results/k31_pairs.gpu.log", "k31"),
          ("cuda/k32/results/k32_final.gpu.log", "k32"), ("cuda/k32/results/k32_shared.gpu.log", "k32"),
          ("cuda/k32/results/k32_leader.gpu.log", "k32"), ("cuda/k32/results/k32_paired.gpu.log", "k32")]
# Jobs that timed a new path and the version before it in the same rounds: log, new version, version before
CONTROLS = [("cuda/k28/results/k28_validated.gpu.log", "k28", "k27"), ("cuda/k30/results/k30_queue.gpu.log", "k30", "k28"),
            ("cuda/k30/results/k30_cube.gpu.log", "k30", "k28")]
CONTROLS += [(log, own, "k30" if own == "k31" else "k31") for log, own in JOBS32]
PATHS32 = {"k31::tiny": "registers", "k31::warp_tile": "registers", "k31::pair_tile": "pair", "k32::ring": "ring",
           "k32::share": "share", "k30::queued": "queue", "k28::batch_gemm": "kernel 28"}


def rounds_of(log, mode):
    """(layout, M, K, N) -> {method: times of the rounds}, and the kernel that each method launched"""
    rounds, ran = {}, {}
    for line in open(ROOT / log):
        if line.startswith("dgr,"):
            p = line.strip().split(",")
            if p[6] == mode:
                rounds.setdefault((p[1], int(p[2]), int(p[3]), int(p[4])), {})[p[5]] = [float(v) for v in p[11].split()]
        m = re.match(r"kernels (n[nt]) (\d+)x(\d+)x(\d+) (\w+): .*?(k\d\d::\w+(?:<[^>]*>)?)", line)
        if m:
            ran[(m[1], int(m[2]), int(m[3]), int(m[4])), m[5]] = m[6]
    return rounds, ran


def faster(ref, own):
    """median over the rounds of how much faster own is, in percent"""
    return round((st.median(r / o for r, o in zip(ref, own)) - 1) * 100, 3)


def cublas(d):
    return [min(a, b) for a, b in zip(d["lt"], d["blas"])]


def latest(mode):
    old, old_ran = rounds_of("cuda/k27/results/k27_final.gpu.log", mode)
    now = {}
    for log, own in JOBS32:
        rounds, ran = rounds_of(log, mode)
        for key, d in rounds.items():
            assert len({len(v) for v in d.values()}) == 1, (log, key)
            now[key] = (d, own, ran[key, own])
    gains = {}
    for log, new, before in CONTROLS:
        for key, d in rounds_of(log, mode)[0].items():
            if new in d and before in d:
                gains.setdefault(key, {})[new] = faster(d[before], d[new])
    out = []
    for key, (d, own, name) in now.items():
        layout, m, k, n = key
        path = "kernel 27" if old_ran[key, "k27"] == name else PATHS32[name.split("<")[0]]
        version = {"registers": "k31", "pair": "k31", "ring": "k32", "share": "k32", "queue": "k30", "kernel 28": "k28"}.get(path)
        cub = cublas(d)
        out.append([f"{m} x {k} x {n}", layout, family(*key), m, k, n, path, round(st.median(cub), 3),
                    faster(cublas(old[key]), old[key]["k27"]), round(st.median(d[own]), 3), faster(cub, d[own]),
                    round(st.median(d["dg"]), 3), faster(cub, d["dg"]), faster(d["dg"], d[own]),
                    gains[key][version] if version else "", sum(a < b for a, b in zip(d[own], cub)), len(cub)])
    out.sort(key=lambda r: r[7])
    return out


HEAD32 = ["size", "layout", "family", "M", "K", "N", "path", "cublas_us", "k27_pct", "k32_us", "k32_pct", "dg_us", "dg_pct",
          "against_dg_pct", "gain_pct", "rounds_ahead", "rounds"]


def counts(values):
    return f"{sum(v > 1 for v in values)} ahead, {sum(-1 <= v <= 1 for v in values)} within 1%, {sum(v < -1 for v in values)} behind"


def longer(values):
    """geometric mean of the time against cuBLAS, in percent"""
    return 100 * (math.exp(st.mean(-math.log(1 + v / 100) for v in values)) - 1)


def summary(rows, mode):
    print(f"{mode}: kernel 32 {counts([r[10] for r in rows])}, kernel 27 {counts([r[8] for r in rows])}; kernel 32 against DeepGEMM {counts([r[13] for r in rows])}")
    top = {"kernel 32": 0, "cuBLAS": 0, "DeepGEMM": 0, "within 1%": 0}
    for r in rows:
        # speeds against cuBLAS in the same rounds
        a, b = sorted([("cuBLAS", 0.0), ("kernel 32", r[10]), ("DeepGEMM", r[12])], key=lambda x: -x[1])[:2]
        top[a[0] if (100 + a[1]) / (100 + b[1]) > 1.01 else "within 1%"] += 1
    print("  fastest of the three:", top)
    for name, g in (("same code as kernel 27", [r for r in rows if r[6] == "kernel 27"]), ("new code", [r for r in rows if r[6] != "kernel 27"])):
        print(f"  {name}: {len(g)} sizes, kernel 27 {counts([r[8] for r in g])}, kernel 32 {counts([r[10] for r in g])}")
    for low, high in ((0, 10), (10, 60), (60, 1e9)):
        g = [r for r in rows if low <= r[7] < high]
        print(f"  cuBLAS {low} to {high:g} us: {len(g)} sizes, kernel 32 {counts([r[10] for r in g])}; time against cuBLAS kernel 27 {longer([r[8] for r in g]):+.1f}%, kernel 32 {longer([r[10] for r in g]):+.1f}%")
    for path in dict.fromkeys(r[6] for r in rows):
        g = [r for r in rows if r[6] == path]
        gain = [r[14] for r in g if r[14] != ""]
        print(f"  {path}: {len(g)} sizes, {counts([r[10] for r in g])}" + (f", gain {min(gain):+.1f} to {max(gain):+.1f}" if gain else ""))


# Kernels 33 to 35. Every job timed the new kernel and the kernel before it in the same 21 rounds, on the sizes that
# the new kernel changed and on the sizes whose machine code changed when the library was built again
JOBS35 = [("cuda/k33/results/k33_final.gpu.log", "k33"), ("cuda/k33/results/k33_recheck.gpu.log", "k33"),
          ("cuda/k34/results/k34_selected.gpu.log", "k34"), ("cuda/k34/results/k34_recheck.gpu.log", "k34"),
          ("cuda/k35/results/k35_selected.gpu.log", "k35"), ("cuda/k35/results/k35_recheck.gpu.log", "k35")]
HEAD35 = ["size", "layout", "family", "M", "K", "N", "changed_in", "job", "cublas_us", "k32_pct", "k35_us", "k35_pct", "dg_us",
          "dg_pct", "against_dg_pct", "rounds_ahead", "rounds", "gain_pct", "gain_rounds_ahead", "gain_rounds", "before_us",
          "after_us", "kernel"]


def own_paths(log, own):
    """sizes on which the kernel of the job takes a path of its own, from lines such as 'K35 path 1024x4096x1024/0 1'"""
    out = set()
    for line in open(ROOT / log):
        m = re.match(rf"K{own[1:]} path (\d+)x(\d+)x(\d+)/([01]) 1$", line.strip())
        if m:
            out.add(("nt" if m[4] == "1" else "nn", int(m[1]), int(m[2]), int(m[3])))
    return out


def latest35(mode):
    """The 64 sizes with kernel 35. A size that kernels 33 to 35 did not time keeps its row of kernel 32"""
    k32 = {(r[1], r[3], r[4], r[5]): r for r in latest(mode)}
    now, changed, gains = {}, {}, {}
    for log, own in JOBS35:
        rounds, ran = rounds_of(log, mode)
        fresh, before = own_paths(log, own), f"k{int(own[1:]) - 1}"
        assert fresh <= set(rounds), log
        for key, d in rounds.items():
            assert set(d) == {before, own, "lt", "blas", "dg"} and {len(v) for v in d.values()} == {21}, (log, key)
            now[key] = (d, own, ran[key, own], log.split("/")[-1])
            if key in fresh:
                changed[key] = "kernel " + own[1:]
                gains[key] = [faster(d[before], d[own]), sum(a < b for a, b in zip(d[own], d[before])), len(d[own]),
                              round(st.median(d[before]), 3), round(st.median(d[own]), 3)]
    out = []
    for key, old in k32.items():
        layout, m, k, n = key
        if key not in now:
            out.append(old[:6] + ["", "17 Dec 2026", old[7], old[10], old[9], old[10]] + old[11:14] + old[15:17] + [""] * 6)
            continue
        d, own, name, log = now[key]
        cub = cublas(d)
        out.append(old[:6] + [changed.get(key, ""), "19 Dec 2026", round(st.median(cub), 3), old[10], round(st.median(d[own]), 3),
                              faster(cub, d[own]), round(st.median(d["dg"]), 3), faster(cub, d["dg"]), faster(d["dg"], d[own]),
                              sum(a < b for a, b in zip(d[own], cub)), len(cub)] + gains.get(key, [""] * 5) + [name])
    assert len(out) == 64 and set(changed) <= set(now) <= set(k32)
    out.sort(key=lambda r: r[8])
    return out


def summary35(rows, mode):
    pct, old, dg, against = [r[11] for r in rows], [r[9] for r in rows], [r[13] for r in rows], [r[14] for r in rows]
    print(f"{mode}: kernel 35 {counts(pct)}, kernel 32 {counts(old)}; DeepGEMM {counts(dg)}; kernel 35 against DeepGEMM {counts(against)}")
    top = {"kernel 35": 0, "cuBLAS": 0, "DeepGEMM": 0, "within 1%": 0}
    for r in rows:
        a, b = sorted([("cuBLAS", 0.0), ("kernel 35", r[11]), ("DeepGEMM", r[13])], key=lambda x: -x[1])[:2]
        top[a[0] if (100 + a[1]) / (100 + b[1]) > 1.01 else "within 1%"] += 1
    print("  fastest of the three:", top)
    print("  any lead counts, against cuBLAS:", sum(v > 0 for v in pct), "| against the faster of cuBLAS and DeepGEMM:",
          sum(v > 0 and a > 0 for v, a in zip(pct, against)))
    for name in ("cubes", "k4096", "linear", "shapes"):
        g = [r for r in rows if r[2] == name or (name == "k4096" and r[1] == "nn" and r[3] == r[5] == 4096)]
        print(f"  {name}: {len(g)} sizes, kernel 35 {counts([r[11] for r in g])}, kernel 32 {counts([r[9] for r in g])}, DeepGEMM {counts([r[13] for r in g])}, against DeepGEMM {counts([r[14] for r in g])}")
    for low, high in ((0, 10), (10, 60), (60, 1e9)):
        g = [r for r in rows if low <= r[8] < high]
        print(f"  cuBLAS {low} to {high:g} us: {len(g)} sizes, kernel 35 {counts([r[11] for r in g])}; time against cuBLAS kernel 32 {longer([r[9] for r in g]):+.1f}%, kernel 35 {longer([r[11] for r in g]):+.1f}%")
    for step in ("kernel 33", "kernel 34", "kernel 35", ""):
        g = [r for r in rows if r[6] == step]
        timed = [r for r in g if r[7] == "19 Dec 2026"]
        gain = [r[17] for r in g if r[17] != ""]
        print(f"  changed in {step or 'none'}: {len(g)} sizes, {len(timed)} timed on 19 Dec, kernel 35 {counts([r[11] for r in g])}, kernel 32 {counts([r[9] for r in g])}"
              + (f", gain {min(gain):+.2f} to {max(gain):+.2f}, rounds ahead {sum(r[18] for r in g)} of {sum(r[19] for r in g)}" if gain else ""))


# Kernels 36 and 37. The jobs of kernel 36 timed all 64 sizes with kernel 35 in the same 21 rounds. The jobs of kernel 37
# timed its 5 sizes with kernel 36 in the same 21 rounds. A later job replaces an earlier one for the same size
JOBS36 = ["cuda/k36/results/k36_suite.gpu.log", "cuda/k36/results/k36_recheck.gpu.log",
          "cuda/k36/results/k36_latest.gpu.log", "cuda/k36/results/k36_confirm.gpu.log"]
JOBS37 = ["cuda/k37/results/k37_selected.gpu.log", "cuda/k37/results/k37_release.gpu.log",
          "cuda/k37/results/k37_recheck.gpu.log"]
HEAD37 = ["size", "layout", "family", "M", "K", "N", "changed_in", "cublas_us", "k35_pct", "k36_pct", "k37_us", "k37_pct",
          "dg_us", "dg_pct", "against_dg_pct", "against_fastest_pct", "rounds_ahead", "rounds", "step36_pct",
          "step36_rounds_ahead", "k35_us", "k36_us", "step37_pct", "step37_rounds_ahead", "before37_us", "after37_us",
          "k36_pct_in_job37", "job36", "job37", "kernel35", "kernel36", "kernel37"]


def short(name):
    """k32::ring<128, 128, true, 7, 2> from the kernel name that the profiler printed"""
    name = re.sub(r"^void ", "", name.strip())
    return name.split("(")[0].strip()


def kernels_of(log):
    """(layout, M, K, N), method -> the kernel that the method launched, from the 'kernels' lines of a log"""
    out = {}
    for line in open(ROOT / log):
        m = re.match(r"kernels (n[nt]) (\d+)x(\d+)x(\d+) (\w+): \d+ per call: (.*)$", line)
        if m:
            out[(m[1], int(m[2]), int(m[3]), int(m[4])), m[5]] = short(m[6])
    return out


def final_rows(jobs, own, mode):
    """key -> (rounds, log, takes a path of its own, kernels), each taken from the last job that timed the size"""
    before, out = f"k{int(own[1:]) - 1}", {}
    for log in jobs:
        # A log of kernel 37 ends with a sanitizer pass that prints the path of sizes that the job did not time
        rounds, names, fresh = rounds_of(log, mode)[0], kernels_of(log), own_paths(log, own)
        for key, d in rounds.items():
            assert set(d) == {before, own, "lt", "blas", "dg"} and {len(v) for v in d.values()} == {21}, (log, key)
            out[key] = (d, log.split("/")[-1], key in fresh, {x: names[key, x] for x in (before, own)})
    return out


def latest37(mode):
    """The 64 sizes with kernel 37. Kernel 35 and kernel 36 are compared in the rounds of the kernel 36 jobs"""
    r36, r37 = final_rows(JOBS36, "k36", mode), final_rows(JOBS37, "k37", mode)
    assert len(r36) == 64 and set(r37) <= set(r36) and all(new for _, _, new, _ in r37.values())
    out = []
    for key, (d, log, new36, names) in r36.items():
        layout, m, k, n = key
        e, log37, new37, names37 = r37.get(key, (None, "", False, {}))
        last, own = (e, "k37") if e else (d, "k36")
        cub, cub36 = cublas(last), cublas(d)
        best = [min(a, b) for a, b in zip(cub, last["dg"])]
        changed = {(True, True): "kernels 36 and 37", (True, False): "kernel 36", (False, True): "kernel 37"}.get((new36, new37), "")
        row = [f"{m} x {k} x {n}", layout, family(*key), m, k, n, changed, round(st.median(cub), 3), faster(cub36, d["k35"]),
               faster(cub36, d["k36"]), round(st.median(last[own]), 3), faster(cub, last[own]), round(st.median(last["dg"]), 3),
               faster(cub, last["dg"]), faster(last["dg"], last[own]), faster(best, last[own]),
               sum(a < b for a, b in zip(last[own], cub)), len(cub), faster(d["k35"], d["k36"]),
               sum(a < b for a, b in zip(d["k36"], d["k35"])), round(st.median(d["k35"]), 3), round(st.median(d["k36"]), 3)]
        row += [faster(e["k36"], e["k37"]), sum(a < b for a, b in zip(e["k37"], e["k36"])), round(st.median(e["k36"]), 3),
                round(st.median(e["k37"]), 3), faster(cublas(e), e["k36"])] if e else [""] * 5
        out.append(row + [log, log37, names["k35"], names["k36"], names37.get("k37", "")])
    out.sort(key=lambda r: r[7])
    return out


def summary37(rows, mode):
    k35, k36, k37, dg, against = ([r[i] for r in rows] for i in (8, 9, 11, 13, 14))
    print(f"{mode}: kernel 37 {counts(k37)}, kernel 36 {counts(k36)}, kernel 35 in the rounds of kernel 36 {counts(k35)}; "
          f"DeepGEMM {counts(dg)}; kernel 37 against DeepGEMM {counts(against)}")
    top = {"kernel 37": 0, "cuBLAS": 0, "DeepGEMM": 0, "within 1%": 0}
    for r in rows:
        a, b = sorted([("cuBLAS", 0.0), ("kernel 37", r[11]), ("DeepGEMM", r[13])], key=lambda x: -x[1])[:2]
        top[a[0] if (100 + a[1]) / (100 + b[1]) > 1.01 else "within 1%"] += 1
    print("  fastest of the three:", top)
    # The work log counts a lead of any size and rounds the percentage to two decimals first
    lead = [round(r[15], 2) for r in rows]
    print("  any lead counts: against cuBLAS", sum(round(v, 2) > 0 for v in k37), "| against the faster of cuBLAS and DeepGEMM",
          sum(v > 0 for v in lead), "ahead,", sum(v == 0 for v in lead), "level,", sum(v < 0 for v in lead), "behind;",
          sum(0 < v <= 1 for v in lead), "of the leads are 1% or less")
    print(f"  median over the sizes: kernel 37 {st.median(k37):+.2f}%, kernel 36 {st.median(k36):+.2f}%, kernel 35 {st.median(k35):+.2f}%")
    for name in ("cubes", "k4096", "linear", "shapes"):
        g = [r for r in rows if r[2] == name or (name == "k4096" and r[1] == "nn" and r[3] == r[5] == 4096)]
        print(f"  {name}: {len(g)} sizes, kernel 37 {counts([r[11] for r in g])}, kernel 36 {counts([r[9] for r in g])}, "
              f"kernel 35 {counts([r[8] for r in g])}, DeepGEMM {counts([r[13] for r in g])}, against DeepGEMM {counts([r[14] for r in g])}")
    for low, high in ((0, 10), (10, 60), (60, 1e9)):
        g = [r for r in rows if low <= r[7] < high]
        print(f"  cuBLAS {low} to {high:g} us: {len(g)} sizes, kernel 37 {counts([r[11] for r in g])}, kernel 35 {counts([r[8] for r in g])}; "
              f"time against cuBLAS kernel 35 {longer([r[8] for r in g]):+.1f}%, kernel 37 {longer([r[11] for r in g]):+.1f}%")
    for name, g in (("a path of kernel 36", [r for r in rows if "36" in r[6]]), ("no path of kernel 36", [r for r in rows if "36" not in r[6]])):
        step = [r[18] for r in g]
        print(f"  {name}: {len(g)} sizes, kernel 36 against kernel 35 {min(step):+.2f} to {max(step):+.2f}, median {st.median(step):+.2f}, "
              f"faster on {sum(v > 0 for v in step)}, by more than 1% on {sum(v > 1 for v in step)}, slower by more than 1% on {sum(v < -1 for v in step)}; "
              f"rounds ahead {sum(r[19] for r in g)} of {21 * len(g)}; kernel 36 {counts([r[9] for r in g])}, kernel 35 {counts([r[8] for r in g])}")
    g = [r for r in rows if "37" in r[6]]
    step = [r[22] for r in g]
    print(f"  a path of kernel 37: {len(g)} sizes, kernel 37 against kernel 36 {min(step):+.2f} to {max(step):+.2f}, rounds ahead "
          f"{sum(r[23] for r in g)} of {21 * len(g)}; kernel 37 {counts([r[11] for r in g])}, kernel 36 in the same rounds {counts([r[26] for r in g])}")


def read(log, word):
    rounds, routes = {}, {}
    for line in open(log):
        if line.startswith("dgr,"):
            p = line.strip().split(",")
            if p[6] == "devf":
                rounds.setdefault((p[1], int(p[2]), int(p[3]), int(p[4])), {})[p[5]] = [float(v) for v in p[11].split()]
        elif line.startswith(word):
            size, path = line[len(word):].split()[:2]
            dims, bt = size.split("/")
            routes[("nt" if bt == "1" else "nn", *map(int, dims.split("x")))] = int(path)
    return rounds, routes


def family(layout, m, k, n):
    if layout == "nt":
        return "linear"
    if m == 4096 and n == 4096:
        return "k4096"
    return "cubes" if m == k == n else "shapes"


def write(name, log, word, kernels, names):
    rounds, routes = read(ROOT / log, word)
    out = []
    for key, d in rounds.items():
        layout, m, k, n = key
        count = len(d["lt"])
        assert count == 15 and all(len(v) == count for v in d.values()), key
        cub = [min(a, b) for a, b in zip(d["lt"], d["blas"])]
        pct = lambda x: round((st.median(c / t for c, t in zip(cub, d[x])) - 1) * 100, 2)
        row = [f"{m} x {k} x {n}", layout, family(*key), m, k, n, names[routes[key]], round(st.median(cub), 3)]
        for x in kernels:
            row += [round(st.median(d[x]), 3), pct(x)] if x in d else ["", ""]
        new, old = kernels[1], kernels[0]
        row += [round((st.median(a / b for a, b in zip(d[old], d[new])) - 1) * 100, 2), sum(a < b for a, b in zip(d[new], cub))]
        out.append(row)
    out.sort(key=lambda r: r[7])
    path = ROOT / "cuda/k29/results" / name
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        head = ["size", "layout", "family", "M", "K", "N", "path", "cublas_us"]
        for x in kernels:
            head += [x + "_us", x + "_pct"]
        w.writerow(head + ["gain_pct", "rounds_ahead"])
        w.writerows(out)
    return out


if __name__ == "__main__":
    c = latest("devf")
    with open(ROOT / "cuda/k29/results/doc_k32.csv", "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([HEAD32] + c)
    summary(c, "devf")
    summary(latest("dev"), "dev")
    e = latest35("devf")
    with open(ROOT / "cuda/k29/results/doc_k35.csv", "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([HEAD35] + e)
    summary35(e, "devf")
    summary35(latest35("dev"), "dev")
    g = latest37("devf")
    with open(ROOT / "cuda/k29/results/doc_k37.csv", "w", newline="") as f:
        csv.writer(f, lineterminator="\n").writerows([HEAD37] + g)
    summary37(g, "devf")
    summary37(latest37("dev"), "dev")
    a = write("doc_k27.csv", "cuda/k27/results/k27_final.gpu.log", "route ", ["k26", "k27", "dg"], PATHS)
    b = write("doc_k28.csv", "cuda/k28/results/k28_validated.gpu.log", "K28 route ", ["k27", "k28", "dg"], PATHS28)
    for rows in (a, b):
        print(len(rows), "sizes")
        for p in dict.fromkeys(r[6] for r in sorted(rows, key=lambda r: r[6])):
            g = [r for r in rows if r[6] == p]
            gain = sorted(r[-2] for r in g)
            print(f"  {p:24s} {len(g):2d} sizes, gain {gain[0]:+.1f} to {gain[-1]:+.1f}, median {st.median(gain):+.1f}; against cuBLAS {min(r[11] for r in g):+.1f} to {max(r[11] for r in g):+.1f}; ahead by more than 1% on {sum(r[11] > 1 for r in g)} | " + ", ".join(r[0].replace(" ", "") for r in g[:9]))
