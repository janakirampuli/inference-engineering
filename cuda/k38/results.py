"""Recompute comparisons for changed routes and keep K37 provenance elsewhere."""
from pathlib import Path
from statistics import median
import csv
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from k31.results import read

selected = {"nn:512x512x512", "nn:512x1024x512", "nn:512x512x2048", "nn:1024x1024x4096",
            "nn:2048x2048x2048", "nn:4096x2048x8192", "nn:6144x6144x6144", "nn:7168x7168x7168"}


def score(path):
    text = path.read_text()
    for key, data in read(path).items():
        shape, mode = key
        layout, dims = shape.split(":")
        assert f"K38 path {dims}/{int(layout=='nt')} {int(shape in selected)}\n" in text
        methods = ("k38","k37","lt","blas","dg")
        assert set(data)==set(methods)
        assert all(len(v)==21 and min(v)>0 for v in data.values())
        ours = data["k38"]
        blas = list(map(min,data["lt"],data["blas"]))
        best = list(map(min,blas,data["dg"]))

        def gain(ref):
            return f"{100*(median(b/a for a,b in zip(ours,ref))-1):.2f}"

        yield key, [*(f"{median(data[m]):.3f}" for m in methods),gain(data["k37"]),gain(best),
                    sum(a<b for a,b in zip(ours,best)),len(ours),gain(blas),gain(data["dg"]),path.name]


if __name__=="__main__":
    paths = [Path(p) for p in sys.argv[1:]] or [root/"k38/results/k38_selected.gpu.log"]
    fresh = {}
    for path in paths:
        fresh.update(score(path))
    assert all((s,m) in fresh for s in selected for m in ("dev","devf"))
    out = csv.writer(sys.stdout,lineterminator="\n")
    base = root/"k37/results/by_size.csv"
    with base.open() as source:
        reader = csv.reader(source)
        out.writerow([col.replace("k36","k37") for col in next(reader)])
        seen = set()
        for row in reader:
            shape, cache = row[:2]
            key = shape, {"warm":"dev","flushed":"devf"}[cache]
            assert key not in seen
            seen.add(key)
            if key in fresh:
                out.writerow([shape,cache,"K38" if shape in selected else "fallback",*fresh.pop(key)])
            else:
                row[2] = "inherited"
                row[4] = row[8] = ""
                row[-1] = "../../"+str((base.parent/row[-1]).resolve().relative_to(root))
                out.writerow(row)
    assert not fresh and len(seen)==128
