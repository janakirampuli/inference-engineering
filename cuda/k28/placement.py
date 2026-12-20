"""Measure K26 queue placement in isolated and sustained calls with the same launch code."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "k26"))
import dg_bench as bench


class Timed(bench.Capi):
    def __init__(self):
        super().__init__()
        self.original, self.lib = self.lib, self
        self.parts = {}

    def __getattr__(self, key):
        return getattr(self.original,key)

    def open(self, name, a, b, c, m, k, n, bt):
        h, msg = super().open(name,a,b,c,m,k,n,bt)
        if not h:
            raise RuntimeError(msg)
        self.parts[h] = [name,m,k,n,int(bt),0]
        return h, msg

    def k26c_time(self, h, count):
        us = self.original.k26c_time(h,count)
        if count > 3:
            row = self.parts[h]
            row[-1] += 1
            if row[-1] % 2 == 0:
                print("sustained",*row[:-1],row[-1]//2,us,self.original.k26c_clock(),self.original.k26c_watts())
        return us


bench.Capi = Timed
bench.LIB = "/root/runs/k28/place.so"
sys.exit(bench.main())
