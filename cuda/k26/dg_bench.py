"""DeepGEMM, cuBLAS and kernel 26 on the same A, B and C, timed by one program on a B200.

    python3 cuda/k26/dg_bench.py <sizes> [key=value]...
    python3 cuda/k26/dg_bench.py warm <sizes> [procs=12]    compiles DeepGEMM's kernels for the sizes, in several processes

<sizes>: names from SETS and sizes such as nt:128x7168x576 (layout:MxKxN), separated by commas.
nn: B is K x N row-major. nt: B is N x K row-major (C = A * B^T, the layout of a linear layer). C is M x N in FP32.

Methods (methods=lt,blas,k26,dg,dglt):
  blas   cublasGemmEx                                     through libk26.so
  lt     cublasLtMatmul with the fastest plan it offers   through libk26.so
  k26    kernel 26, with options as in the bench (k26:sg1:tc128)
  dg     DeepGEMM's own kernel: bf16_gemm_nt or bf16_gemm_nn after use_deterministic_algorithms(True)
  dglt   the same call with that switch off: DeepGEMM then calls cuBLASLt by itself

Every method is checked against an FP64 product over all of C. Three times are taken:
  dev    the time of the kernels of one call on the device, as the profiler of PyTorch reports it (Kineto, which reads
         CUPTI). Each call is waited for before the next one starts, so the device is idle when a call starts.
  devf   the same time, taken as DeepGEMM's own tests take it: a kernel that reads 256 MB of other data runs before
         each call, so that A, B and C are not in the L2 cache, and the calls are not waited for one by one
  row    microseconds per call for calls in a row with one wait at the end, which the bench of kernel 26 reports.
         For dg and dglt it includes the host work that DeepGEMM does on every call. The profiler slows launches
         down for the rest of the process once it has run, so row is only taken with prof=0, in a run of its own.

The clock of a B200 moves between about 1,350 and 1,965 MHz with the load of the last tenths of a second, so dev and
devf are taken in a way that gives every method the same clock:
  - The methods take turns. A round has `calls` calls of each method, in a new random order of the methods, and a
    method's time is the median of its calls over all rounds (15 rounds of 6 calls by default).
  - A pass of the same rounds that is not timed comes before the timed pass, so that the clock has settled.
  - lt uses the plan of cuBLASLt's heuristic that is the fastest in rounds of the same kind (tune=1): every plan gets
    `tune_calls` calls in each of `tune_rounds` rounds, a plan's time in a round is divided by the mean of all plans in
    that round, and the plan with the lowest median of these quotients is taken and checked. With tune=0, and for row,
    lt uses the plan that is the fastest for calls in a row, as the bench of kernel 26 chooses it.
Lines of the log: dgcsv (median, mean and minimum of a method), dgr (the clock before and after the timed pass, the
quartiles and the median of each round), dgp (the median over the rounds of a method's time over the time of lt and
of blas in the same round).
keys: prof=1 (dev and devf) calls=6 rounds=15 flush=1 tune=1 tune_calls=2 tune_rounds=10 row=0 rows=3 (timed rows of a
method) ms=20 (length of a row) methods=lt,blas,k26,dg,dglt
"""

import ctypes
import os
import random
import statistics
import subprocess
import sys
import time

LIB = "/root/runs/k26/bin/libk26.so"
CUDA_LIBS = "/usr/local/cuda/lib64/"


def system_cuda_first():
    """PyTorch brings its own cuBLAS and CUDA runtime. A library that is already loaded is used by every later
    load of the same name, so these calls give the whole process the libraries of the toolkit"""
    for name in ("libcudart.so.13", "libcublasLt.so.13", "libcublas.so.13"):
        ctypes.CDLL(CUDA_LIBS + name, mode=ctypes.RTLD_GLOBAL)
LINEAR_NK = [(2112, 7168), (576, 7168), (24576, 1536), (32768, 512), (7168, 16384), (4096, 7168), (7168, 2048), (256, 7168)]
SETS = {
    "quick": ["nt:128x7168x576", "nt:4096x7168x576", "nn:2048x512x2048", "nn:4096x4096x4096"],
    # the sizes of DeepGEMM's own BF16 test: B is N x K
    "linear": [f"nt:{m}x{k}x{n}" for m in (128, 4096) for n, k in LINEAR_NK],
    "cubes": [f"nn:{s}x{s}x{s}" for s in (1024, 1536, 2048, 2560, 3072, 4096, 5120, 6144, 7168, 8192)],
    "k4096": [f"nn:4096x{k}x4096" for k in (64, 128, 256, 512, 768, 1024, 1536, 2048, 2560, 3072, 6144, 8192)],
    "shapes": ["nn:256x4096x256", "nn:512x8192x512", "nn:1024x256x1896", "nn:1000x512x1896", "nn:1001x1008x1000", "nn:2048x512x2048",
               "nn:1024x4096x1024", "nn:2048x4096x2048", "nn:1024x8192x1024", "nn:4096x4096x136", "nn:2048x1024x8192",
               "nn:5000x3000x6000", "nn:8192x1024x2048", "nn:8192x2048x4096", "nn:4096x2048x8192", "nn:4000x4096x4104",
               "nn:16384x512x1024", "nn:1024x512x16384"],
    "small": ["nn:8x8x8", "nn:128x128x128", "nn:256x256x256", "nn:512x512x512", "nn:512x1024x512", "nn:512x512x2048",
              "nn:300x200x520", "nn:1024x1024x4096"],
}


def parse_sizes(spec):
    out = []
    for part in spec.split(","):
        for s in SETS.get(part, [part]):
            layout, dims = s.split(":")
            m, k, n = (int(v) for v in dims.split("x"))
            if layout not in ("nn", "nt"):
                raise SystemExit(f"bad layout in {s}")
            if (layout, m, k, n) not in out:
                out.append((layout, m, k, n))
    return out


def keys(args, defaults):
    d = dict(defaults)
    for a in args:
        k, _, v = a.partition("=")
        if k not in d:
            raise SystemExit(f"bad key {k}")
        d[k] = type(d[k])(v) if not isinstance(d[k], str) else v
    return d


def make_inputs(torch, layout, M, K, N):
    """A, B in BF16 with values in [0, 1), and C in FP32"""
    g = torch.Generator(device="cuda")
    g.manual_seed(1234 + M + 3 * K + 7 * N)
    a = torch.rand(M, K, device="cuda", generator=g).to(torch.bfloat16)
    b = torch.rand((N, K) if layout == "nt" else (K, N), device="cuda", generator=g).to(torch.bfloat16)
    d = torch.empty(M, N, device="cuda", dtype=torch.float32)
    return a, b, d


def dg_call(deep_gemm, layout):
    return deep_gemm.bf16_gemm_nt if layout == "nt" else deep_gemm.bf16_gemm_nn


def warm_some(sizes):
    """Calls DeepGEMM's kernel once for each size, so that the kernel is compiled and in the cache"""
    import torch
    import deep_gemm

    deep_gemm.use_deterministic_algorithms(True)
    for layout, M, K, N in sizes:
        t0 = time.time()
        try:
            a, b, d = make_inputs(torch, layout, M, K, N)
            dg_call(deep_gemm, layout)(a, b, d)
            torch.cuda.synchronize()
            print(f"warm {layout} {M}x{K}x{N}: {time.time() - t0:.1f} s", flush=True)
        except Exception as e:  # a size that DeepGEMM does not take is reported by the bench itself
            print(f"warm {layout} {M}x{K}x{N}: failed: {str(e)[:300]}", flush=True)
        del a, b, d


def warm_all(sizes, procs):
    t0 = time.time()
    parts = [sizes[i::procs] for i in range(procs)]
    ps = []
    for part in parts:
        if part:
            spec = ",".join(f"{l}:{m}x{k}x{n}" for l, m, k, n in part)
            ps.append(subprocess.Popen([sys.executable, __file__, "warm1", spec]))
    rc = [p.wait() for p in ps]
    print(f"warm: {len(sizes)} sizes in {len(ps)} processes, {time.time() - t0:.1f} s, exit codes {sorted(set(rc))}", flush=True)


class Capi:
    def __init__(self):
        lib = ctypes.CDLL(LIB)
        vp, cp, ci = ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int
        lib.k26c_init.restype, lib.k26c_init.argtypes = ci, [cp, ci]
        lib.k26c_open.restype, lib.k26c_open.argtypes = vp, [cp, vp, vp, vp, ci, ci, ci, ci, cp, ci]
        lib.k26c_launch.restype, lib.k26c_launch.argtypes = None, [vp]
        lib.k26c_time.restype, lib.k26c_time.argtypes = ctypes.c_double, [vp, ctypes.c_long]
        lib.k26c_tune.restype, lib.k26c_tune.argtypes = ci, [vp]
        lib.k26c_set_plan.restype, lib.k26c_set_plan.argtypes = ci, [vp, ci]
        lib.k26c_found.restype, lib.k26c_found.argtypes = ci, [vp]
        lib.k26c_status.restype, lib.k26c_status.argtypes = ci, [vp]
        lib.k26c_close.restype, lib.k26c_close.argtypes = None, [vp]
        lib.k26c_clock.restype, lib.k26c_clock.argtypes = ci, []
        lib.k26c_watts.restype, lib.k26c_watts.argtypes = ci, []
        self.lib = lib
        msg = ctypes.create_string_buffer(400)
        self.cublas_version = lib.k26c_init(msg, 400)
        if self.cublas_version < 0:
            raise SystemExit("k26c_init: " + msg.value.decode())

    def open(self, name, a, b, d, M, K, N, bt):
        msg = ctypes.create_string_buffer(800)
        h = self.lib.k26c_open(name.encode(), a.data_ptr(), b.data_ptr(), d.data_ptr(), M, K, N, int(bt), msg, 800)
        return h, msg.value.decode()


class Timer:
    """Device times of kernels from the profiler of PyTorch. A marker kernel ends the calls of each method.

    The profiler does not always report every kernel of a session: in two of five runs it left out the last call and
    marker of one session, and in one run the first three kernels of the first session. A session therefore starts and
    ends with a few kernels that are not used for anything, the names of the marker and of the flush are read from
    sessions that are repeated until two in a row agree, and a session in which the kernels of a block of calls do
    not add up is taken again (ProfilerLost)"""

    def __init__(self, torch):
        self.torch = torch
        self.mark = torch.zeros(4, device="cuda")
        self.pad = torch.zeros(4, device="cuda")
        self.flush_n = int(256e6 // 4)
        self.pad_names = set()
        self.marker_names = self._names(lambda: self.mark.add_(1.0))
        self.flush_names = self._names(self.flush)
        pad_names = self._names(lambda: self.pad.neg_())
        print(f"timer: marker kernels {sorted(self.marker_names)}", flush=True)
        print(f"timer: flush kernels {sorted(self.flush_names)}", flush=True)
        print(f"timer: kernels at the two ends of a session {sorted(pad_names)}", flush=True)
        if not self.marker_names:
            raise SystemExit("the profiler shows no kernel for the marker")
        if self.marker_names & self.flush_names:
            raise SystemExit("the marker and the flush share a kernel name")
        if pad_names and not pad_names & (self.marker_names | self.flush_names):
            self.pad_names = pad_names
        else:
            print("timer: sessions run without kernels at their two ends", flush=True)

    def flush(self):
        # DeepGEMM's tests push 256 MB through the L2 cache like this before each call
        self.torch.empty(self.flush_n, dtype=self.torch.int, device="cuda").sum()

    def _ends(self):
        if self.pad_names:
            for _ in range(4):
                self.pad.neg_()
            self.torch.cuda.synchronize()

    def _kernels(self, prof):
        cuda = self.torch.autograd.DeviceType.CUDA
        evs = [e for e in prof.events() if e.device_type == cuda]
        evs.sort(key=lambda e: e.time_range.start)
        return [(e.name, float(e.time_range.end - e.time_range.start)) for e in evs]

    def _names(self, fn):
        """The names of the kernels of fn: every name that a session showed, from sessions that are repeated until
        two in a row show the same names and no other name was seen before"""
        torch = self.torch
        seen, last = set(), None
        for _ in range(8):
            fn()
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                for _ in range(3):
                    fn()
                torch.cuda.synchronize()
            names = {n for n, _ in self._kernels(prof)}
            seen |= names
            if names and names == last and names == seen:
                break
            last = names
        return seen

    def drive(self, methods, orders, calls, flush):
        """The calls of a pass: for each round, `calls` calls of every method in the order of that round, and the
        marker kernel after the calls of a method"""
        torch = self.torch
        for order in orders:
            for i in order:
                prep, call = methods[i]
                prep()
                for _ in range(calls):
                    if flush:
                        self.flush()
                        call()
                    else:
                        call()
                        torch.cuda.synchronize()
                self.mark.add_(1.0)
                torch.cuda.synchronize()

    def run(self, methods, orders, calls, flush):
        """methods: [(prep, call)]. orders: for each round the order of the methods.
        Returns for each method the times of its calls in microseconds, in the order of the rounds, the kernels of
        a call, and their names"""
        torch = self.torch
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            self._ends()
            self.drive(methods, orders, calls, flush)
            self._ends()
        seq = [i for order in orders for i in order]
        times = [[] for _ in methods]
        per_call = [0] * len(methods)
        names = [set() for _ in methods]
        seg, at = [], 0
        for name, us in self._kernels(prof):
            if name in self.pad_names:
                continue
            if name in self.marker_names:
                if at < len(seq):
                    i = seq[at]
                    names[i].update(n for n, _ in seg)
                    if len(seg) % calls:
                        raise ProfilerLost(f"the profiler shows {len(seg)} kernels for a block of {calls} calls")
                    if seg:  # a block without kernels is a method that failed, such as a plan that cuBLASLt refuses
                        c = len(seg) // calls
                        if per_call[i] not in (0, c):
                            raise ProfilerLost(f"the profiler shows {per_call[i]} and {c} kernels for a call of the same method")
                        per_call[i] = c
                        times[i] += [sum(u for _, u in seg[j * c:(j + 1) * c]) for j in range(calls)]
                at += 1
                seg = []
            elif not (flush and name in self.flush_names):
                seg.append((name, us))
        if at != len(seq) or seg:
            raise ProfilerLost(f"the profiler shows {at} markers for {len(seq)} blocks of calls, and {len(seg)} kernels after the last")
        return times, per_call, names


class ProfilerLost(RuntimeError):
    """The profiler did not report every kernel of a session. The session is then taken again"""


def timed(timer, pc, orders, calls, flush, what, may_fail=False):
    """timer.run, taken again if the profiler lost kernels. None after three tries.
    Every method must have a time for every call. With may_fail a method may also have no times at all"""
    want = len(orders) * calls
    for attempt in range(3):
        try:
            got = timer.run(pc, orders, calls, flush)
            if any(len(t) != want and not (may_fail and not t) for t in got[0]):
                raise ProfilerLost(f"the methods have {' '.join(str(len(t)) for t in got[0])} times for {want} calls each")
            return got
        except ProfilerLost as e:
            print(f"note {what}: {e}; try {attempt + 1} of 3", flush=True)
    return None


def shuffled(rng, n, rounds):
    orders = []
    for _ in range(rounds):
        o = list(range(n))
        rng.shuffle(o)
        orders.append(o)
    return orders


def by_round(t, calls):
    """the median of each round of a method's times, or None if a round is not whole"""
    if not t or len(t) % calls:
        return None
    return [statistics.median(t[r:r + calls]) for r in range(0, len(t), calls)]


def bench(sizes, opt):
    system_cuda_first()
    import torch
    import deep_gemm

    torch.cuda.init()
    capi = Capi()
    lib = capi.lib
    print(f"device: {torch.cuda.get_device_name(0)} | torch {torch.__version__} for CUDA {torch.version.cuda} | "
          f"deep_gemm {deep_gemm.__version__} | cuBLAS {capi.cublas_version} | SMs for DeepGEMM {deep_gemm.get_num_sms()}", flush=True)
    timer = Timer(torch) if opt["prof"] else None
    wanted = opt["methods"].split(",")
    rng = random.Random(4096)
    all_ok = True
    t_start = time.time()
    for layout, M, K, N in sizes:
        t_size = time.time()
        size = f"{M}x{K}x{N}"
        bt = layout == "nt"
        try:
            a, b, d = make_inputs(torch, layout, M, K, N)
            ref = a.double() @ (b.double().T if bt else b.double())
        except Exception as e:
            print(f"skip {layout} {size}: {str(e)[:200]}", flush=True)
            continue

        def check():
            torch.cuda.synchronize()
            diff = (d.double() - ref).abs()
            bad = int((~(diff <= 1e-3 * ref.abs() + 1e-6)).sum())
            rel = float((diff / (ref.abs() + 1e-30)).nan_to_num(nan=float("inf")).max())
            return bad, rel

        methods = []  # name, prep, call, handle
        for name in wanted:
            if name in ("dg", "dglt"):
                fn = dg_call(deep_gemm, layout)
                methods.append((name, (lambda det=(name == "dg"): deep_gemm.use_deterministic_algorithms(det)),
                                (lambda fn=fn: fn(a, b, d)), None))
            else:
                h, msg = capi.open(name, a, b, d, M, K, N, bt)
                if not h:
                    print(f"skip {layout} {size} {name}: {msg}", flush=True)
                    continue
                if name == "lt" and not (timer and opt["tune"]):
                    print(f"lt {layout} {size}: plan {lib.k26c_tune(h)} of {lib.k26c_found(h)}", flush=True)
                elif name.startswith("k26"):
                    print(f"plan {layout} {size} {name}: {msg}", flush=True)
                methods.append((name, (lambda: None), (lambda h=h: lib.k26c_launch(h)), h))

        # the first call (DeepGEMM compiles here if the cache does not have the kernel) and the check of every method
        live = []
        for name, prep, call, h in methods:
            try:
                t0 = time.time()
                d.fill_(float("nan"))
                prep()
                call()
                bad, rel = check()
                first = time.time() - t0
                d.fill_(float("nan"))
                call()
                bad2, rel2 = check()
            except Exception as e:
                print(f"skip {layout} {size} {name}: {str(e)[:300]}", flush=True)
                continue
            ok = bad == 0 and bad2 == 0 and (h is None or lib.k26c_status(h) == 0)
            all_ok &= ok
            print(f"check {layout} {size} {name}: {bad + bad2} elements off in 2 calls, max rel error {max(rel, rel2):.3g}, "
                  f"first call {first:.2f} s{'' if ok else '  FAILED'}", flush=True)
            if ok:
                live.append((name, prep, call, h))
        if not live:
            continue

        pc = [(prep, call) for _, prep, call, _ in live]
        calls = opt["calls"]
        orders = shuffled(rng, len(live), opt["rounds"] if timer else opt["rows"])
        regimes = ([("dev", False)] + ([("devf", True)] if opt["flush"] else [])) if timer else []
        lt_h = next((h for name, _, _, h in live if name == "lt"), None)
        for regime, flush in regimes:
            for prep, call in pc:  # a few calls first
                prep()
                for _ in range(5):
                    call()
                torch.cuda.synchronize()
            if lt_h is not None and opt["tune"] and lib.k26c_found(lt_h) > 1:
                # the plan of cuBLASLt that is the fastest in rounds of this kind
                plans = [i for i in range(lib.k26c_found(lt_h)) if lib.k26c_set_plan(lt_h, i) == i]
                tc = opt["tune_calls"]
                ppc = [((lambda i=i: lib.k26c_set_plan(lt_h, i)), (lambda: lib.k26c_launch(lt_h))) for i in plans]
                got = timed(timer, ppc, shuffled(rng, len(plans), opt["tune_rounds"]), tc, flush, f"{layout} {size} lt plans {regime}",
                            may_fail=True)
                rm = dict(zip(plans, (by_round(t, tc) for t in got[0]))) if got else {}
                rm = {i: r for i, r in rm.items() if r}  # a plan that failed has no times
                if rm:
                    means = [statistics.fmean(r[j] for r in rm.values()) for j in range(opt["tune_rounds"])]
                    score = {i: statistics.median(v / m for v, m in zip(r, means)) for i, r in rm.items()}
                    best = min(score, key=score.get)
                    how = "time of each plan over the mean of the plans: " + " ".join(f"{i}:{v:.3f}" for i, v in score.items())
                else:
                    best = max(0, lib.k26c_tune(lt_h))
                    how = "no plan could be timed in rounds, so the fastest plan for calls in a row is taken"
                lib.k26c_set_plan(lt_h, best)
                d.fill_(float("nan"))
                lib.k26c_launch(lt_h)
                bad, rel = check()
                ok = bad == 0 and lib.k26c_status(lt_h) == 0
                all_ok &= ok
                print(f"lt {layout} {size} {regime}: plan {best} of {lib.k26c_found(lt_h)}, {bad} elements off, max rel error {rel:.3g}"
                      f"{'' if ok else '  FAILED'} | {how}", flush=True)
                if not ok:
                    continue
            elif lt_h is not None:
                print(f"lt {layout} {size} {regime}: plan as opened, {lib.k26c_found(lt_h)} offered", flush=True)
            timer.drive(pc, orders, calls, flush)  # the same pass, not timed
            torch.cuda.synchronize()
            clock0 = lib.k26c_clock()
            got = timed(timer, pc, orders, calls, flush, f"{layout} {size} {regime}")
            clock = lib.k26c_clock()
            if got is None:
                print(f"skip {layout} {size} {regime}: the profiler lost kernels in 3 tries", flush=True)
                all_ok = False
                continue
            times, per_call, names = got
            rounds = {name: by_round(t, calls) for (name, _, _, _), t in zip(live, times)}
            for (name, _, _, _), t, c, ns in zip(live, times, per_call, names):
                if not t:
                    print(f"note {layout} {size} {name} {regime}: the profiler shows no kernel", flush=True)
                    continue
                print(f"dgcsv,{layout},{M},{K},{N},{name},{regime},{statistics.median(t):.3f},{statistics.fmean(t):.3f},{min(t):.3f},"
                      f"{len(t)},{c},{clock}", flush=True)
                q = statistics.quantiles(t, n=4)
                rm = rounds[name]
                print(f"dgr,{layout},{M},{K},{N},{name},{regime},{clock0},{clock},{q[0]:.3f},{q[2]:.3f},"
                      f"{' '.join(f'{v:.2f}' for v in rm) if rm else ''}", flush=True)
                pair = []
                for other in ("lt", "blas"):
                    rr = rounds.get(other)
                    pair.append(f"{statistics.median(v / w for v, w in zip(rm, rr)):.4f}" if rm and rr and len(rm) == len(rr) else "")
                print(f"dgp,{layout},{M},{K},{N},{name},{regime},{pair[0]},{pair[1]}", flush=True)
                if regime == "dev":
                    print(f"kernels {layout} {size} {name}: {c} per call: {' | '.join(sorted(n[:90] for n in ns))}", flush=True)
        if opt["row"] and not timer:
            # Every method runs at the clock that its own load leaves: a row that is not timed comes before each
            # timed row of the same length, and the rounds go through the methods in a new order each time
            samples = [[] for _ in live]
            clocks = [0] * len(live)
            us = opt["ms"] * 1000.0
            for order in orders:
                for i in order:
                    name, prep, call, h = live[i]
                    prep()
                    if h is not None:
                        c = int(min(200000, max(3, us / max(0.5, lib.k26c_time(h, 3)))))
                        lib.k26c_time(h, c)
                        samples[i].append(lib.k26c_time(h, c))
                    else:
                        t0 = time.perf_counter()
                        for _ in range(20):
                            call()
                        torch.cuda.synchronize()
                        c = int(min(200000, max(3, us / max(0.5, (time.perf_counter() - t0) * 1e6 / 20))))
                        for _ in range(c):
                            call()
                        torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        for _ in range(c):
                            call()
                        torch.cuda.synchronize()
                        samples[i].append((time.perf_counter() - t0) * 1e6 / c)
                    clocks[i] = lib.k26c_clock()
            for (name, _, _, _), t, clk in zip(live, samples, clocks):
                print(f"dgcsv,{layout},{M},{K},{N},{name},row,{statistics.median(t):.3f},{statistics.fmean(t):.3f},"
                      f"{min(t):.3f},{len(t)},0,{clk}", flush=True)
        for _, _, _, h in methods:
            if h is not None:
                lib.k26c_close(h)
        del a, b, d, ref
        print(f"done {layout} {size} in {time.time() - t_size:.1f} s, {time.time() - t_start:.1f} s since the start", flush=True)
    print("ALL CHECKS PASSED" if all_ok else "CHECK FAILED", flush=True)
    return 0 if all_ok else 2


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    if sys.argv[1] == "warm1":
        warm_some(parse_sizes(sys.argv[2]))
        return 0
    if sys.argv[1] == "warm":
        opt = keys(sys.argv[3:], {"procs": 12})
        warm_all(parse_sizes(sys.argv[2]), opt["procs"])
        return 0
    opt = keys(sys.argv[2:], {"prof": 1, "calls": 6, "rounds": 15, "flush": 1, "tune": 1, "tune_calls": 2, "tune_rounds": 10,
                              "row": 0, "rows": 3, "ms": 20, "methods": "lt,blas,k26,dg,dglt"})
    return bench(parse_sizes(sys.argv[1]), opt)


if __name__ == "__main__":
    sys.exit(main())
