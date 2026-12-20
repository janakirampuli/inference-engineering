"""Write one row per size and cache state. Use --screen for the smaller tuning sweeps."""
import csv
import statistics
import sys
from collections import defaultdict

samples = defaultdict(lambda: defaultdict(dict))
routes = {}
paths = ["original", "slim32", "slim64", "nt144", "pair128", "mixed", "direct"]
screen = "--screen" in sys.argv[2:]
with open(sys.argv[1]) as f:
    lines = f.read().splitlines()
profile = "ALL CHECKS PASSED" in lines
if not ("PASS" in lines or profile) or not any(line.startswith("[mrun] exit 0 ") for line in lines):
    raise SystemExit("incomplete benchmark")
for line in lines:
    if line.startswith("skip ") or "FAILED" in line:
        raise SystemExit(line)
    if line.startswith("check ") and not profile and line.split()[-1] != "0":
        raise SystemExit(line)
    if line.startswith("route ") and profile:
        _, shape, path, *_ = line.split()
        if not screen and shape in routes:
            raise SystemExit(f"{shape} duplicate route")
        routes[shape] = paths[int(path)]
    if line.startswith("dgr,"):
        _, layout, m, k, n, method, mode, _, _, _, _, values = line.split(",")
        shape = f"{m}x{k}x{n}/{int(layout == 'nt')}"
        for i, us in enumerate(values.split()):
            r = samples[shape, mode][i]
            if method in r:
                raise SystemExit("duplicate round")
            r[method] = float(us)
    if line.startswith("sample,"):
        _, shape, mode, i, method, us, mhz = line.split(",")
        r = samples[shape, mode][int(i)]
        if method in r:
            raise SystemExit("duplicated sample")
        r[method] = float(us)

if not samples:
    raise SystemExit("no timing data")
if not screen and (len(routes) != 64 or set(samples) != {(s, m) for s in routes for m in ("dev", "devf")}):
    raise SystemExit("expected 64 sizes in both cache states")
out = csv.writer(sys.stdout, lineterminator="\n")
baseline = "k26:g2" if screen and all("k26:g2" in r[0] for r in samples.values()) else "k26"
if screen:
    out.writerow(("shape", "mode", "method", "us", "tflops", "vs_best_pct", f"vs_{baseline}_pct", "rounds"))
else:
    out.writerow(("shape", "cache", "path", "k27_us", "k26_us", "lt_us", "blas_us", "dg_us", "k27_tflops",
                  "vs_best_pct", "vs_k26_pct", "vs_dg_pct", "wins_best", "wins_k26", "rounds"))
for (shape, mode), rounds in samples.items():
    m, k, n = map(int, shape.split("/")[0].split("x"))
    methods = rounds[0].keys()
    if not screen and (methods != {"k27","k26","lt","blas","dg"} or len(rounds) != 15):
        raise SystemExit(f"{shape} missing profiler data")
    if set(rounds) != set(range(len(rounds))) or any(r.keys() != methods for r in rounds.values()):
        raise SystemExit(f"{shape} missing samples")
    med = {name: statistics.median(r[name] for r in rounds.values()) for name in methods}
    for name in sorted(methods) if screen else ["k27"]:
        tflops = f"{2*m*k*n/med[name]/1e6:.1f}"
        best = [min(r["blas"], r["lt"]) / r[name] for r in rounds.values()]
        prev = [r[baseline] / r[name] for r in rounds.values()]
        ratios = [f"{100*(statistics.median(x)-1):.2f}" for x in (best, prev)]
        if screen:
            out.writerow((shape, mode, name, med[name], tflops, *ratios, len(rounds)))
            continue
        dg = statistics.median(r["dg"] / r[name] for r in rounds.values())
        out.writerow((shape, "warm" if mode == "dev" else "flushed", routes[shape],
                      *(med[v] for v in ("k27", "k26", "lt", "blas", "dg")), tflops, *ratios,
                      f"{100*(dg-1):.2f}", sum(x > 1 for x in best), sum(x > 1 for x in prev), len(rounds)))
