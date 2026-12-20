"""Replace K34 rows only where the selected path or its machine code changed."""
import csv
import sys
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from k31.results import read

selected = {"nt:4096x2048x7168", "nt:4096x16384x7168", "nt:4096x1536x24576",
            "nt:4096x512x32768", "nn:4096x2048x8192", "nn:8192x2048x4096",
            "nn:1024x4096x1024", "nn:1024x8192x1024"}
rebuilt = {"nn:1024x1024x1024", "nt:128x512x32768", "nt:128x7168x4096", "nt:4096x7168x256",
           "nt:4096x7168x576", "nt:128x16384x7168", "nt:128x2048x7168", "nn:1536x1536x1536"}


def paired(times):
    assert set(times) == {"k34", "k35", "lt", "blas", "dg"}
    assert all(len(t) == 21 and min(t) > 0 for t in times.values())
    ours = times["k35"]
    cublas = list(map(min, times["lt"], times["blas"]))
    best = list(map(min, cublas, times["dg"]))

    def gain(ref):
        return f"{100*(median(b/a for a, b in zip(ours, ref))-1):.2f}"

    return [*(f"{median(times[key]):.3f}" for key in ("k35", "k34", "lt", "blas", "dg")),
            gain(times["k34"]), gain(best), sum(a < b for a, b in zip(ours, best)),
            len(ours), gain(cublas), gain(times["dg"])]


if __name__ == "__main__":
    paths = [Path(p) for p in sys.argv[1:]] or [
        root/f"k35/results/k35_{tag}.gpu.log" for tag in ("selected", "recheck")
    ]
    fresh = {}
    for path in paths:
        text = path.read_text()
        for (shape, mode), times in read(path).items():
            layout, dims = shape.split(":")
            assert f"K35 path {dims}/{int(layout == 'nt')} {int(shape in selected)}\n" in text
            fresh[shape, mode] = paired(times), path.name
    assert set(fresh) == {(s, m) for s in selected | rebuilt for m in ("dev", "devf")}

    out = csv.writer(sys.stdout, lineterminator="\n")
    with (root/"k34/results/by_size.csv").open() as source:
        reader = csv.reader(source)
        out.writerow([col.replace("k33", "k34") for col in next(reader)])
        for row in reader:
            shape, cache = row[:2]
            key = shape, {"warm":"dev", "flushed":"devf"}[cache]
            if key in fresh:
                data, log = fresh.pop(key)
                impl = "K35" if shape in selected else "K35 rebuilt"
                out.writerow([shape, cache, impl, *data, log])
            else:
                row[2] = "inherited " + row[2].removeprefix("inherited ")
                row[4] = row[8] = ""
                out.writerow(row)
    assert not fresh
