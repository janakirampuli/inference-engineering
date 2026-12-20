"""Compare local DeepGEMM changes on identical CUDA graphs using the K26 timing harness."""
import ctypes as ct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "k26"))
import dg_bench as bench

bench.LIB = "/root/runs/k27/libk27.so"
root = Path("/root/runs/k28")


class Replay:
    def __init__(self, variant, a, b, d, m, k, n, bt):
        import torch
        import deep_gemm
        self.lib = ct.CDLL(str(root / "capture.so"))
        p = ct.c_void_p
        self.lib.begin.argtypes = [p]
        self.lib.begin.restype = None
        self.lib.end_capture.argtypes = [p, ct.c_char_p, ct.c_char_p]
        self.lib.end_capture.restype = p
        self.lib.replay.argtypes = [p, p]
        self.lib.replay.restype = None
        self.lib.release.argtypes = [p]
        self.lib.release.restype = None
        layout = "nt" if bt else "nn"
        deep_gemm.use_deterministic_algorithms(True)
        gemm = bench.dg_call(deep_gemm, layout)
        folder = b"" if variant == "base" else str(root / variant).encode()
        key = f"{layout}{n}x{k}-".encode()
        stream = torch.cuda.Stream()
        torch.cuda.synchronize()
        with torch.cuda.stream(stream):
            gemm(a, b, d)
            stream.synchronize()
            self.lib.begin(stream.cuda_stream)
            gemm(a, b, d)
            self.handle = self.lib.end_capture(stream.cuda_stream, folder, key)
        self.stream = torch.cuda.current_stream().cuda_stream
        # Exercise cancellation and require bitwise parity with the upstream kernel.
        a[:, ::2].neg_()
        b[::3, :].neg_()
        gemm(a, b, d)
        reference = d.clone()
        d.fill_(float("nan"))
        self.run()
        if not torch.equal(d.view(torch.int32), reference.view(torch.int32)):
            raise RuntimeError(f"signed mismatch {variant} {layout} {m}x{k}x{n}")
        a[:, ::2].neg_()
        b[::3, :].neg_()
        print("signed bitwise pass", variant, layout, m, k, n, flush=True)

    def run(self):
        self.lib.replay(self.handle, self.stream)

    def close(self):
        self.lib.release(self.handle)


class Short:
    def __init__(self, width, a, b, d, m, k, n, bt, library=root / "short.so"):
        self.lib = ct.CDLL(str(library))
        p, i = ct.c_void_p, ct.c_int
        self.lib.bind_short.argtypes = [i, p, p, p, i, i, i, i]
        self.lib.bind_short.restype = p
        self.lib.run_short.argtypes = self.lib.free_short.argtypes = [p]
        self.lib.run_short.restype = i
        self.lib.free_short.restype = None
        self.handle = self.lib.bind_short(width, a.data_ptr(), b.data_ptr(), d.data_ptr(), m, k, n, int(bt))
        if not self.handle:
            raise ValueError("short kernel setup failed")
        self.check_signed(a, b, d, m, k, n, bt, width)

    def check_signed(self, a, b, d, m, k, n, bt, width):
        a[:, ::2].neg_()
        b[::3, :].neg_()
        reference = a.double() @ (b.T if bt else b).double()
        d.fill_(float("nan"))
        self.run()
        error = (d.double() - reference).abs()
        failed = ~(error <= .002 + .00005 * reference.abs())
        if failed.any().item():
            i, j = failed.nonzero()[0].tolist()
            raise RuntimeError(f"{failed.sum().item()} signed FP64 failures, first {(i,j)} "
                               f"{d[i,j].item()} vs {reference[i,j].item()}, max abs {error.max().item()}")
        a[:, ::2].neg_()
        b[::3, :].neg_()
        print("signed FP64 pass", width, m, k, n, flush=True)

    def run(self):
        status = self.lib.run_short(self.handle)
        if status:
            raise RuntimeError(f"CUDA launch error {status}")

    def close(self):
        self.lib.free_short(self.handle)


class WithGraphs(bench.Capi):
    def __init__(self):
        super().__init__()
        self.original = self.lib
        self.lib = self

    def __getattr__(self, name):
        return getattr(self.original, name)

    def open(self, name, *args):
        if name == "k28":
            return Short(0, *args), ""
        if name.startswith("graph-"):
            return Replay(name[6:], *args), ""
        if name.startswith("short"):
            return Short(int(name[5:]), *args), ""
        return super().open(name, *args)

    def k26c_launch(self, h):
        return h.run() if isinstance(h, (Replay, Short)) else self.original.k26c_launch(h)

    def k26c_close(self, h):
        return h.close() if isinstance(h, (Replay, Short)) else self.original.k26c_close(h)

    def k26c_status(self, h):
        return 0 if isinstance(h, (Replay, Short)) else self.original.k26c_status(h)


if __name__ == "__main__":
    bench.Capi = WithGraphs
    sys.exit(bench.main())
