"""Keep the K35 reference in its own shared object."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from k35.bench import Persistent, Short, bench


class Tuned(Persistent):
    def open(self, name, *args):
        if name=="k36":
            return Short(0, *args, library="/root/runs/k36/test.so"), ""
        return super().open(name, *args)


if __name__ == "__main__":
    bench.Capi = Tuned
    sys.exit(bench.main())
