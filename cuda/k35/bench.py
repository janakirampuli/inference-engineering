"""Use the saved K34 shared library as the paired control."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from k34.bench import ShortK, Short, bench


class Persistent(ShortK):
    def open(self, name, *args):
        if name=="k35":
            return Short(0, *args, library="/root/runs/k35/test.so"), ""
        return super().open(name, *args)


if __name__ == "__main__":
    bench.Capi = Persistent
    sys.exit(bench.main())
