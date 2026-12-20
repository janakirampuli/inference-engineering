"""Rescore changed routes against the saved K36 control and the three libraries."""
import csv
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from k31.results import read
from k36.results import paired

selected = {"nt:128x512x32768", "nt:128x2048x7168", "nt:128x7168x4096",
            "nt:128x1536x24576", "nt:4096x1536x24576"}


def score(path):
    text = path.read_text()
    rows = {}
    for (shape, mode), times in read(path).items():
        layout, dims = shape.split(":")
        assert f"K37 path {dims}/{int(layout=='nt')} {int(shape in selected)}\n" in text
        assert set(times) == {"k36", "k37", "lt", "blas", "dg"}
        # Keep the same 21-round statistic as the baseline scorecard.
        times["k35"] = times.pop("k36")
        times["k36"] = times.pop("k37")
        rows[shape, mode] = [*paired(times), path.name]
    return rows


if __name__ == "__main__":
    paths = [Path(p) for p in sys.argv[1:]] or [
        root/f"k37/results/k37_{tag}.gpu.log" for tag in ("selected","release","recheck")]
    fresh = {}
    for path in paths:
        fresh.update(score(path))
    assert all((s,m) in fresh for s in selected for m in ("dev","devf"))
    out = csv.writer(sys.stdout, lineterminator="\n")
    with (root/"k36/results/by_size.csv").open() as source:
        reader = csv.reader(source)
        out.writerow([col.replace("k35","k36") for col in next(reader)])
        seen = set()
        for row in reader:
            shape, cache = row[:2]
            key = shape, {"warm":"dev", "flushed":"devf"}[cache]
            assert key not in seen
            seen.add(key)
            if key in fresh:
                out.writerow([shape, cache, "K37" if shape in selected else "fallback", *fresh.pop(key)])
            else:
                row[2] = "inherited"
                row[4] = row[8] = ""
                row[-1] = "../../k36/results/" + row[-1]
                out.writerow(row)
    assert not fresh and len(seen)==128
