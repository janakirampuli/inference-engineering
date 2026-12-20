"""Keep the K33 control in its original shared object."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from k33.bench import Selected, Short, bench


class ShortK(Selected):
    def open(self, name, *args):
        if name=="k34":
            return Short(0, *args, library="/root/runs/k34/test.so"), ""
        return super().open(name, *args)


if __name__ == "__main__":
    bench.Capi = ShortK
    sys.exit(bench.main())
