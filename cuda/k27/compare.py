"""Run the existing K26 profiler against K27 on a B200, using the same methods and plan selection."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "k26"))
import dg_bench

dg_bench.LIB = "/root/runs/k27/libk27.so"

if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.argv += ["linear,cubes,k4096,shapes,small", "methods=lt,blas,k26,k27,dg"]
    sys.exit(dg_bench.main())
