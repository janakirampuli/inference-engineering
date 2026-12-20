"""Compare shuffled rounds from the same job, retaining unaffected K32 rows."""
import csv
from pathlib import Path
from statistics import median
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from k31.results import read


def paired(times):
    ours = times["k33"]
    assert set(times) == {"k32", "k33", "lt", "blas", "dg"}
    assert all(len(t) == 21 and min(t) > 0 for t in times.values())
    best = [min(r) for r in zip(times["lt"], times["blas"], times["dg"])]

    def gain(ref):
        return f"{100*(median(b/a for a, b in zip(ours, ref))-1):.2f}"

    return [*(f"{median(times[key]):.3f}" for key in ("k33", "k32", "lt", "blas", "dg")),
            gain(times["k32"]), gain(best), sum(a < b for a, b in zip(ours, best)), len(ours)]


if __name__ == "__main__":
    selected = {"nn:2560x2560x2560", "nt:128x512x32768", "nt:128x7168x4096", "nt:4096x7168x256"}
    rebuilt = {"nn:1000x512x1896", "nn:1024x256x1896", "nn:512x512x512", "nn:512x1024x512",
               "nn:512x512x2048", "nn:1024x1024x1024"}
    paths = [Path(p) for p in sys.argv[1:]] or [
        root/f"k33/results/k33_{tag}.gpu.log" for tag in ("final", "recheck")
    ]
    fresh = {}
    for path in paths:
        # A later binary supersedes only the shapes it actually ran.
        data = read(path)
        text = path.read_text()
        for shape, _ in data:
            layout, dims = shape.split(":")
            assert f"K33 path {dims}/{int(layout == 'nt')} {int(shape in selected)}\n" in text
        fresh.update(data)
    assert set(fresh) == {(shape, mode) for shape in selected | rebuilt for mode in ("dev", "devf")}
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["shape", "cache", "source", "us", "k32_us", "lt_us", "blas_us", "dg_us",
                     "vs_k32_pct", "vs_fastest_pct", "wins", "rounds"])
    with (root/"k32/results/by_size.csv").open() as source:
        for r in csv.DictReader(source):
            shape, cache = r["shape"], r["cache"]
            key = shape, "dev" if cache == "warm" else "devf"
            if key in fresh:
                impl = "K33" if shape in selected else "K33 rebuilt"
                writer.writerow([shape, cache, impl, *paired(fresh.pop(key))])
            else:
                writer.writerow([shape, cache, "inherited " + r["source"], r["us"], "",
                                 r["lt_us"], r["blas_us"], r["dg_us"], "", r["vs_fastest_pct"],
                                 r["wins"], r["rounds"]])
    assert not fresh
