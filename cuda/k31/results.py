"""Summarize paired rounds. Lower time wins, positive throughput deltas favor K31."""
import csv
from pathlib import Path
from statistics import median
import sys


def read(path):
    text = path.read_text()
    if "ALL CHECKS PASSED" not in text or "CHECK FAILED" in text or "[mrun] exit 0" not in text:
        raise ValueError(f"incomplete run in {path}")
    samples = {}
    for line in text.splitlines():
        if not line.startswith("dgr,"):
            continue
        _, layout, m, k, n, name, mode, *_, times = line.split(",")
        shape = f"{layout}:{m}x{k}x{n}"
        group = samples.setdefault((shape, mode), {})
        assert name not in group
        group[name] = list(map(float, times.split()))
    return samples


def summarize(shape, mode, group):
    libs = ("lt", "blas", "dg")
    ours = group["k31"]
    assert all(len(t) == len(ours) and min(t)>0 for t in group.values())
    best = [min(r) for r in zip(*(group[name] for name in libs))]

    def gain(other):
        return f"{100*(median(t/o for o,t in zip(ours,other))-1):.2f}"

    return [shape, {"dev":"warm", "devf":"flushed"}[mode],
            *(f"{median(group[name]):.3f}" if name in group else "" for name in ("k31","k30",*libs)),
            gain(group["k30"]) if "k30" in group else "", gain(best),
            sum(o<t for o,t in zip(ours,best)), len(ours)]


if __name__ == "__main__":
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["shape","cache","k31_us","k30_us","lt_us","blas_us","dg_us",
                  "vs_k30_pct","vs_fastest_pct","wins","rounds"])
    root = Path(__file__).with_name("results")
    files = [Path(p) for p in sys.argv[1:]] or [root/f"k31_{tag}.gpu.log" for tag in ("verify","rest","edge","pairs")]
    rows = {}
    for path in files:
        samples = read(path)
        # Use the final binary for every shape whose dispatch or SASS changed.
        replacement = not sys.argv[1:] and path.name in ("k31_edge.gpu.log","k31_pairs.gpu.log")
        for key, methods in samples.items():
            assert (key in rows)==replacement
            if replacement:
                assert "k30" in methods and len(methods["k31"])==21
            rows[key] = summarize(*key,methods)
    assert rows and all((s,m) in rows for s,_ in rows for m in ("dev","devf"))
    if not sys.argv[1:]:
        assert len(rows)==128 and sum(bool(r[3]) for r in rows.values())==26
    out.writerows(rows.values())
