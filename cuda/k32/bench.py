"""K32 against the saved K31 binary under the existing device timer."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from k31.bench import Trial, Short, bench, suite

changed = [
    "nn:1001x1008x1000", "nn:4096x4096x136", "nn:1024x8192x1024",
    "nt:4096x7168x256", "nn:1024x4096x1024", "nn:1024x1024x4096",
    "nn:2048x512x2048", "nn:2048x2048x2048", "nn:2048x4096x2048",
    "nn:1536x1536x1536", "nt:128x2048x7168", "nt:128x16384x7168",
    "nt:4096x7168x576", "nn:1000x512x1896", "nn:1024x256x1896",
]
assert set(changed) <= set(suite)
bench.SETS["changed32"] = changed
bench.SETS["recheck32"] = changed + [
    "nn:512x512x512", "nn:512x1024x512", "nn:512x512x2048", "nn:1024x1024x1024",
]


class Ring(Trial):
    def open(self, name, *args):
        if name == "k32":
            return Short(0, *args, library="/root/runs/k32/test.so"), ""
        return super().open(name, *args)


if __name__ == "__main__":
    bench.Capi = Ring
    sys.exit(bench.main())
