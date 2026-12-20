"""Summarize paired device times. Treat each profiler invocation as a separate comparison."""
import csv
from pathlib import Path
from statistics import median
import sys

out = csv.writer(sys.stdout, lineterminator="\n")
summary = sys.argv[1:2] == ["--summary"]
if summary:
    out.writerow(("layout","m","k","n","cache","path","k28_us","k27_us","lt_us","blas_us","dg_us","k28_tflops",
                  "vs_k27_pct","vs_best_blas_pct","vs_dg_pct","wins_k27","wins_blas","rounds"))
else:
    out.writerow(("job", "part", "layout", "m", "k", "n", "cache", "method", "us", "baseline", "baseline_us",
                  "gain_pct", "wins", "rounds", "best_blas_us", "vs_best_blas_pct"))


def gain(base, current):
    return f"{100 * (median(b / v for b, v in zip(base, current)) - 1):.2f}"


for filename in sys.argv[2 if summary else 1:]:
    path = Path(filename)
    lines = path.read_text().splitlines()
    if not lines[-1].startswith("[mrun] exit 0 "):
        raise ValueError(filename)
    part, passed = 0, 0
    timings, routes = {}, {}
    for line in lines:
        if line.startswith("device:"):
            part += 1
        if line.startswith("skip ") or "FAILED" in line:
            raise ValueError(line)
        if line == "ALL CHECKS PASSED":
            passed += 1
        if line.startswith("K28 route "):
            _, _, shape, route = line.split()
            routes[shape] = ("previous", "nn16", "nn32", "nt192", "nt224")[int(route)]
        if line.startswith("dgr,"):
            _, layout, m, k, n, method, mode, _, _, _, _, values = line.split(",")
            row = timings.setdefault((part,layout,m,k,n,mode), {})
            if method in row:
                raise ValueError(line)
            row[method] = [float(v) for v in values.split()]
    if not timings or part != passed:
        raise ValueError("incomplete run")
    for key, row in timings.items():
        part, layout, m, k, n, mode = key
        if row.keys() != timings[(*key[:-1], "dev" if mode == "devf" else "devf")].keys():
            raise ValueError(key)
        base = next(m for m in ("graph-stock","graph-base","k27","k26:g2") if m in row)
        ref = row[base]
        if len(ref) < 5 or any(len(v) != len(ref) for v in row.values()):
            raise ValueError(key)
        nv = list(map(min, row["lt"], row["blas"])) if "lt" in row else None
        if summary:
            if len(ref) != 15 or set(row) != ({"k27","k28","lt","blas","dg"} if part == 1 else {"k27","k28","lt","blas"}):
                raise ValueError(key)
            current = row["k28"]
            route = routes[f"{m}x{k}x{n}/{int(layout=='nt')}"]
            tflops = 2*int(m)*int(k)*int(n)/median(current)/1e6
            out.writerow((layout,m,k,n,"flushed" if mode == "devf" else "warm",route,
                          *(median(row[v]) if v in row else "" for v in ("k28","k27","lt","blas","dg")),
                          round(tflops,1),gain(ref,current),gain(nv,current),gain(row["dg"],current) if "dg" in row else "",
                          sum(a < b for a,b in zip(current,ref)),sum(a < b for a,b in zip(current,nv)),len(ref)))
            continue
        for name, values in row.items():
            if name == base:
                continue
            out.writerow((path.name, part, layout, m, k, n, "flushed" if mode == "devf" else "warm", name,
                          median(values), base, median(ref), gain(ref, values), sum(a < b for a,b in zip(values,ref)),
                          len(ref), median(nv) if nv else "", gain(nv, values) if nv else ""))
