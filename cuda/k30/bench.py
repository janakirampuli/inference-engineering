"""Reuse K28 checks and K26 profiling with a separate library for the trial kernels."""
import ctypes as ct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "k28"))
from bench import Short, WithGraphs, bench


class Trial(WithGraphs):
    def open(self, name, *args):
        if name in ("packed", "normal"):
            h = Short(int(name == "packed"), *args, library="/root/runs/k30/queue.so")
            h.name, h.calls = name, 0
            return h, ""
        if name.startswith("order"):
            return Short(int(name[5:]), *args, library="/root/runs/k30/order.so"), ""
        if name.startswith("s30_") or name == "k30":
            mode = 0 if name == "k30" else int(name[4:])
            return Short(mode, *args, library="/root/runs/k30/stream.so"), ""
        return super().open(name, *args)

    def k26c_time(self, h, count):
        if not isinstance(h, Short):
            return self.original.k26c_time(h,count)
        timer = h.lib.time_queue
        timer.argtypes = [ct.c_void_p,ct.c_long]
        timer.restype = ct.c_double
        us = timer(h.handle,count)
        if us <= 0:
            raise RuntimeError("CUDA event timing failed")
        if count > 3:
            h.calls += 1
            if h.calls%2 == 0:
                print("sustained",h.name,h.calls//2,us,self.original.k26c_clock(),self.original.k26c_watts())
        return us


if __name__ == "__main__":
    bench.Capi = Trial
    sys.exit(bench.main())
