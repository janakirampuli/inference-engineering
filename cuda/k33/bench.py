"""Keep K32 in its original shared object as a same-run control."""
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from k32.bench import Ring, Short, bench


class Selected(Ring):
    def open(self, name, *args):
        if name=="k33":
            return Short(0, *args, library="/root/runs/k33/test.so"), ""
        return super().open(name, *args)


if __name__ == "__main__":
    bench.Capi = Selected
    sys.exit(bench.main())
