"""Use the saved K36 object and its exact library benchmark settings."""
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from k36.bench import Tuned, Short, bench


class Profiled(Tuned):
    def open(self, name, *args):
        if name=="k37":
            return Short(0, *args, library="/root/runs/k37/test.so"), ""
        return super().open(name, *args)


if __name__ == "__main__":
    bench.Capi = Profiled
    sys.exit(bench.main())
