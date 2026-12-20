"""Use the saved K37 library in the same shuffled rounds."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from k37.bench import Profiled, Short, bench


class Driver(Profiled):
    def open(self, name, *args):
        if name=="k38":
            return Short(0, *args, library="/root/runs/k38/test.so"), ""
        return super().open(name, *args)


if __name__=="__main__":
    bench.Capi = Driver
    sys.exit(bench.main())
