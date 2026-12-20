"""Reuse the K31 rows for shapes whose dispatch is unchanged."""
import csv
from pathlib import Path
from statistics import median
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from k31.results import read


def paired(times):
    ours = times["k32"]
    assert len(ours)==21 and set(times)=={"k31","k32","lt","blas","dg"}
    assert all(len(t)==len(ours) and min(t)>0 for t in times.values())
    best = [min(r) for r in zip(times["lt"], times["blas"], times["dg"])]

    def gain(ref):
        return f"{100*(median(b/a for a,b in zip(ours,ref))-1):.2f}"

    return [*(f"{median(times[key]):.3f}" for key in ("k32","k31","lt","blas","dg")),
            gain(times["k31"]), gain(best), sum(a<b for a,b in zip(ours,best)), len(ours)]


if __name__ == "__main__":
    tags = ("final","shared","leader","paired")
    paths = [Path(p) for p in sys.argv[1:]] or [root/f"k32/results/k32_{tag}.gpu.log" for tag in tags]
    recompiled = {"nn:512x512x512","nn:512x1024x512","nn:512x512x2048","nn:1024x1024x1024"}
    fresh = {}
    for path in paths:
        # Later runs replace earlier measurements of the same shape.
        fresh.update(read(path))
    assert len(fresh)==38 and recompiled <= {shape for shape,_ in fresh}
    assert all((shape,mode) in fresh for shape,_ in fresh for mode in ("dev","devf"))
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["shape","cache","source","us","k31_us","lt_us","blas_us","dg_us",
                     "vs_k31_pct","vs_fastest_pct","wins","rounds"])
    with (root/"k31/results/by_size.csv").open() as source:
        for r in csv.DictReader(source):
            shape,cache = r["shape"],r["cache"]
            key = shape, "dev" if cache=="warm" else "devf"
            if key in fresh:
                impl = "K32 pair" if shape in recompiled else "K32"
                writer.writerow([shape,cache,impl,*paired(fresh.pop(key))])
            else:
                writer.writerow([shape,cache,"K31",r["k31_us"],"",r["lt_us"],r["blas_us"],
                                 r["dg_us"],"",r["vs_fastest_pct"],r["wins"],r["rounds"]])
    assert not fresh
