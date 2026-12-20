"""Build the offline report from the four recorded benchmark suites. No GPU required."""
import csv
import json
from pathlib import Path
from statistics import median

here = Path(__file__).resolve().parent
cuda = here.parent
runs = []


def rows(path):
    with (cuda / path).open(newline="") as f:
        yield from csv.DictReader(f)


def add(version, layout, dims, cache, us, nvidia, pct, **extra):
    m, k, n = map(int, dims)
    runs.append(dict(v=version, layout=layout, m=m, k=k, n=n, cache=cache, us=float(us),
                     nv=float(nvidia), gain=float(pct), **extra))


for r in rows("k25/results/by_size.csv"):
    add(25, "nt" if r["b_layout"] == "N x K" else "nn", (r["M"],r["K"],r["N"]), "row",
        r["kernel25_us"],r["cublas_us"],r["speed_pct"])

for r in rows("k26/results/three_way.csv"):
    # K26 chooses one NVIDIA method per shape. Preserve that convention in the archive.
    cache = {"dev": "warm", "devf": "flushed", "row": "row"}[r["regime"]]
    ratio = float(r["k26_vs_cublas_rounds"] or r["k26_vs_cublas"])
    dg_ratio = float(r["k26_vs_dg_rounds"] or r["k26_vs_dg"])
    add(26,r["layout"],(r["M"],r["K"],r["N"]),cache,r["k26_us"],r["cublas_us"],
        round(100*(1/ratio-1),2), dg=float(r["dg_us"]), dgGain=round(100*(1/dg_ratio-1),2),
        lt=float(r["lt_us"]), blas=float(r["blas_us"]))

for v, log in [(27,"k27_final"), (28,"k28_validated")]:
    raw = (cuda / f"k{v}/results/{log}.gpu.log").read_text().splitlines()
    assert raw[-1].startswith("[mrun] exit 0 ") and "ALL CHECKS PASSED" in raw
    samples = {}
    for line in raw:
        if line.startswith("dgr,"):
            _, layout, m, k, n, method, mode, *_, values = line.split(",")
            key = layout,m,k,n,"warm" if mode=="dev" else "flushed"
            group = samples.setdefault(key,{})
            assert method not in group
            group[method] = list(map(float,values.split()))
            assert len(group[method]) == 15

    for r in rows(f"k{v}/results/by_size.csv"):
        if v == 27:
            shape, bt = r["shape"].split("/")
            layout = "nt" if bt=="1" else "nn"
            m,k,n = shape.split("x")
        else:
            layout,m,k,n = (r[t] for t in ("layout","m","k","n"))
        vs = samples.pop((layout,m,k,n,r["cache"]))
        current, previous = vs[f"k{v}"], vs[f"k{v-1}"]
        best = list(map(min,vs["lt"],vs["blas"]))

        def speed(ref):
            return round(100*(median(a/b for a,b in zip(ref,current))-1),2)

        assert median(current) == float(r[f"k{v}_us"])
        assert speed(best) == float(r["vs_best_pct" if v==27 else "vs_best_blas_pct"])
        assert speed(previous) == float(r[f"vs_k{v-1}_pct"])
        if "dg" in vs:
            assert speed(vs["dg"]) == float(r["vs_dg_pct"])
        add(v,layout,(m,k,n),r["cache"],median(current),min(median(vs["lt"]),median(vs["blas"])),speed(best),
            path=r["path"], prior=median(previous), priorGain=speed(previous), lt=median(vs["lt"]),
            blas=median(vs["blas"]), dg=median(vs["dg"]) if "dg" in vs else None,
            dgGain=speed(vs["dg"]) if "dg" in vs else None, samples=vs)
    assert not samples

assert len(runs) == len({(r["v"],r["cache"],r["layout"],r["m"],r["k"],r["n"]) for r in runs}) == 424
selected = [r for r in runs if r["v"] == 28 and r["path"] != "previous"]
for cache,expected in (("flushed",7.8),("warm",11.04)):
    values = [r["priorGain"] for r in selected if r["cache"] == cache]
    assert len(values)==17 and min(values)>0 and median(values)==expected

template = (here/"report.template.html").read_text()
assert template.count("<!--BENCHMARKS-->") == 1
data = json.dumps(runs,allow_nan=False,separators=(",",":")).replace("<","\\u003c")
target = here/"results/b200-gemm.html"
target.write_text(template.replace("<!--BENCHMARKS-->",data))
print(f"{target}   {len(runs)} rows   {target.stat().st_size:,} bytes")
