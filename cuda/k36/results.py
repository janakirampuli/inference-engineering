"""Score all K36 and K35 timings from the same shuffled rounds."""
import csv
from pathlib import Path
from statistics import median
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from k31.results import read

selected = {
    "nn:300x200x520", "nn:4096x4096x136", "nn:1001x1008x1000", "nn:1024x1024x1024",
    "nn:1024x4096x1024", "nn:1024x8192x1024", "nn:1024x256x1896", "nt:128x7168x4096",
    "nt:4096x7168x2112", "nn:2048x2048x2048", "nn:2048x4096x2048", "nn:4096x1536x4096",
    "nn:4096x2048x4096", "nn:4096x2560x4096", "nn:8192x1024x2048", "nn:4096x2048x8192",
    "nn:8192x2048x4096", "nn:3072x3072x3072", "nn:6144x6144x6144", "nn:7168x7168x7168",
    "nn:8192x8192x8192", "nn:1536x1536x1536", "nt:128x2048x7168", "nt:4096x7168x576",
    "nt:128x1536x24576", "nn:512x512x2048", "nn:1000x512x1896", "nt:4096x7168x256",
    "nn:2560x2560x2560", "nt:128x512x32768",
}


def paired(times):
    assert set(times) == {"k35", "k36", "lt", "blas", "dg"}
    assert all(len(t) == 21 and min(t) > 0 for t in times.values())
    ours = times["k36"]
    cublas = list(map(min, times["lt"], times["blas"]))
    best = list(map(min, cublas, times["dg"]))

    def gain(ref):
        return f"{100*(median(b/a for a, b in zip(ours, ref))-1):.2f}"

    return [*(f"{median(times[key]):.3f}" for key in ("k36", "k35", "lt", "blas", "dg")),
            gain(times["k35"]), gain(best), sum(a < b for a, b in zip(ours, best)),
            len(ours), gain(cublas), gain(times["dg"])]


if __name__ == "__main__":
    paths = [Path(p) for p in sys.argv[1:]] or [
        root/f"k36/results/k36_{tag}.gpu.log" for tag in ("suite", "recheck", "latest", "confirm")]
    fresh = {}
    for path in paths:
        text = path.read_text()
        for (shape, mode), times in read(path).items():
            layout, dims = shape.split(":")
            flag = f"K36 path {dims}/{int(layout == 'nt')} {int(shape in selected)}\n"
            fresh[shape, mode] = paired(times), path.name, flag in text
    assert len(fresh)==128
    out = csv.writer(sys.stdout, lineterminator="\n")
    with (root/"k35/results/by_size.csv").open() as source:
        reader = csv.reader(source)
        out.writerow([col.replace("k34","k35") for col in next(reader)])
        for row in reader:
            shape, cache = row[:2]
            key = shape, {"warm":"dev", "flushed":"devf"}[cache]
            data, log, matched = fresh.pop(key)
            assert matched, f"unexpected path for {shape} in {log}"
            impl = "K36" if shape in selected else "fallback"
            out.writerow([shape, cache, impl, *data, log])
    assert not fresh
