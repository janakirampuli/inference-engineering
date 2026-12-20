"""Merge only paired K34 measurements into the K33 scorecard."""
import csv
from pathlib import Path
from statistics import median
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from k31.results import read


def paired(times, kernel):
    ours = times[kernel]
    assert all(len(t) == len(ours) and min(t) > 0 for t in times.values())
    if kernel == "k34":
        assert len(ours) == 21 and set(times) == {"k33", "k34", "lt", "blas", "dg"}
    cublas = [min(r) for r in zip(times["lt"], times["blas"])]
    best = [min(r) for r in zip(cublas, times["dg"])]

    def gain(ref):
        return f"{100*(median(b/a for a, b in zip(ours, ref))-1):.2f}"

    return [f"{median(ours):.3f}", f"{median(times['k33']):.3f}" if kernel == "k34" else "",
            *(f"{median(times[key]):.3f}" for key in ("lt", "blas", "dg")),
            gain(times["k33"]) if kernel == "k34" else "", gain(best),
            sum(a < b for a, b in zip(ours, best)), len(ours), gain(cublas), gain(times["dg"])]


def previous():
    # Match the order of replacements in the three earlier scorecards.
    runs = {}
    for kernel, tags in (("k31", ("verify", "rest", "edge", "pairs")),
                         ("k32", ("final", "shared", "leader", "paired")),
                         ("k33", ("final", "recheck"))):
        for tag in tags:
            path = root/kernel/"results"/f"{kernel}_{tag}.gpu.log"
            for key, times in read(path).items():
                runs[key] = kernel, times, path.name
    return runs


if __name__ == "__main__":
    selected = {"nn:2048x512x2048", "nn:1024x1024x4096", "nn:2048x2048x2048", "nn:2048x4096x2048",
                "nn:512x512x2048", "nn:1000x512x1896", "nn:1024x256x1896"}
    selected.update({"nn:512x512x512", "nn:512x1024x512"})
    rebuilt = {"nn:1024x1024x1024", "nt:128x512x32768"}
    paths = [Path(p) for p in sys.argv[1:]] or [
        root/f"k34/results/k34_{tag}.gpu.log" for tag in ("selected", "recheck")
    ]
    fresh = {}
    evidence = {}
    for path in paths:
        data = read(path)
        for key in data:
            evidence[key] = path
        fresh.update(data)
    assert set(fresh) == {(sh, mode) for sh in selected | rebuilt for mode in ("dev", "devf")}
    for (shape, _), path in evidence.items():
        layout, dims = shape.split(":")
        assert f"K34 path {dims}/{int(layout == 'nt')} {int(shape in selected)}\n" in path.read_text()
    old = previous()
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["shape", "cache", "source", "us", "k33_us", "lt_us", "blas_us", "dg_us",
                  "vs_k33_pct", "vs_fastest_pct", "wins", "rounds", "vs_cublas_pct", "vs_dg_pct", "log"])
    with (root/"k33/results/by_size.csv").open() as source:
        for row in csv.DictReader(source):
            shape, cache = row["shape"], row["cache"]
            key = shape, "dev" if cache == "warm" else "devf"
            if key in fresh:
                impl = "K34" if shape in selected else "K34 rebuilt"
                out.writerow([shape, cache, impl, *paired(fresh.pop(key), "k34"), evidence[key].name])
            else:
                inherited = "inherited " + row["source"].removeprefix("inherited ")
                kernel, times, filename = old[key]
                values = paired(times, kernel)
                assert values[0] == row["us"] and values[6] == row["vs_fastest_pct"]
                out.writerow([shape, cache, inherited, *values, filename])
    assert not fresh
