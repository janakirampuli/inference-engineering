"""Rebuild the paired K30 comparison from the completed validation job."""
import csv
from pathlib import Path
from statistics import median
import sys

root = Path(__file__).resolve().parent
job = sys.argv[1] if len(sys.argv)>1 else "final"
rounds, shapes, parts = {"final": (15,23,2), "queue": (21,5,2), "cube": (31,1,1)}[job]
queue = job != "final"
log = (root / f"results/k30_{job}.gpu.log").read_text().splitlines()
assert log[-1].startswith("[mrun] exit 0 ") and log.count("ALL CHECKS PASSED") == parts
assert not any(line.startswith("skip ") or "FAILED" in line for line in log)
assert "========= ERROR SUMMARY: 0 errors" in log
assert "========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)" in log
widths, samples = {}, {}
for line in log:
    if line.startswith("K30 width "):
        _, _, size, w = line.split()
        assert size.endswith("/0") and size[:-2] not in widths
        widths[size[:-2]] = int(w)
    if line.startswith("dgr,"):
        _, layout, m, k, n, method, mode, *_, values = line.split(",")
        row = samples.setdefault((m,k,n,mode), {})
        assert layout == "nn" and method not in row and mode in ("dev","devf")
        row[method] = list(map(float,values.split()))
        assert len(row[method]) == rounds and min(row[method]) > 0

assert len(samples) == 2*len(widths) == 2*shapes
if queue:
    assert set(widths) == {line.split()[-1] for line in log if line.startswith("K30 packed ")}
if job == "cube":
    assert set(widths) == {"4096x4096x4096"} and all("dg" in row for row in samples.values())
out = csv.writer(sys.stdout,lineterminator="\n")
out.writerow(["m","k","n","cache","path","k30_us","k28_us","lt_us","blas_us","dg_us","tflops",
              "vs_k28_pct","vs_best_pct","vs_dg_pct","wins_k28","wins_best","rounds"])
for (m,k,n,mode), row in samples.items():
    assert row.keys() == samples[m,k,n,"dev" if mode=="devf" else "devf"].keys()
    size = "x".join((m,k,n))
    us = median(row["k30"])
    nv = list(map(min,row["lt"],row["blas"]))

    def score(ref):
        return round(100*(median(x/y for x,y in zip(ref,row["k30"]))-1),2)

    def wins(ref):
        return sum(x > y for x,y in zip(ref,row["k30"]))

    path = "packed" if queue else ("nn"+str(widths[size]) if widths[size] else "previous")
    out.writerow([m,k,n,"flushed" if mode=="devf" else "warm",path,us,median(row["k28"]),
                  median(row["lt"]),median(row["blas"]),median(row["dg"]) if "dg" in row else "",
                  round(2*int(m)*int(k)*int(n)/us/1e6,1),score(row["k28"]),score(nv),
                  score(row["dg"]) if "dg" in row else "",wins(row["k28"]),wins(nv),len(nv)])
