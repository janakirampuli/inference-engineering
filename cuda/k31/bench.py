"""K30 and K31 under the same paired profiler and signed FP64 checks as K28."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "k28"))
from bench import Short, WithGraphs, bench

suite = [s for group in ("linear", "cubes", "k4096", "shapes", "small") for s in bench.SETS[group]]
changed = ["nn:" + shape for shape in (
    "8x8x8", "128x128x128", "256x256x256", "300x200x520", "512x512x512",
    "512x1024x512", "512x512x2048", "1001x1008x1000", "1024x1024x1024",
    "1024x4096x1024", "1000x512x1896",
)]
extra = ["nt:128x2048x7168", "nn:4096x4096x136"]
assert len(set(suite)) == 64 and set(changed+extra) <= set(suite)
bench.SETS["changed"] = changed+extra
bench.SETS["extra"] = extra
bench.SETS["rest"] = [s for s in suite if s not in changed+extra]


class Trial(WithGraphs):
    def open(self, name, *args):
        if name == "k30":
            return Short(0, *args, library="/root/runs/k30/stream.so"), ""
        if name == "k31":
            return Short(0, *args, library="/root/runs/k31/test.so"), ""
        return super().open(name, *args)


if __name__ == "__main__":
    bench.Capi = Trial
    sys.exit(bench.main())
