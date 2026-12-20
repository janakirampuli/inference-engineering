"""Diagnose the signed 4096-cubed case with the same inputs on every kernel."""
from bench import Short, WithGraphs, bench

bench.system_cuda_first()
import torch


class Probe(Short):
    def check_signed(self, *args):
        # All methods see the same signed inputs and output poisoning below.
        pass


torch.cuda.init()
api = WithGraphs()
s = 4096
a, b, d = bench.make_inputs(torch, "nn", s, s, s)
args = a, b, d, s, s, s, False
methods = {"k28": Probe(0, *args)}
for name in ("k27","k26","blas","lt"):
    h, msg = api.open(name,*args)
    assert h, msg
    methods[name] = h
a[:, ::2].neg_()
b[::3, :].neg_()
generator = torch.Generator(device="cuda").manual_seed(42)
failed = False
for case in ("periodic", "random", "integer"):
    if case == "random":
        a.uniform_(-1,1,generator=generator)
        b.uniform_(-1,1,generator=generator)
    if case == "integer":
        a.random_(-5,6,generator=generator)
        b.random_(-5,6,generator=generator)
    ref = a.double() @ b.double()
    print("case",case)
    for name, h in methods.items():
        d.fill_(float("nan"))
        api.k26c_launch(h)
        if name == "k28":
            k28 = d.clone()
        diff = (d.double()-ref).abs()
        bad = ~(diff <= .002 + .00005 * ref.abs())
        print(name, "outside",bad.sum().item(), "nonfinite",(~d.isfinite()).sum().item(),
              "max",diff.max().item(), "mean",diff.mean().item(), "max vs K28",(d-k28).abs().max().item())
        if bad.any().item():
            i,j = bad.nonzero()[0].tolist()
            print("first", i,j,d[i,j].item(), ref[i,j].item())
        failed |= bad.any().item() or (case == "integer" and not torch.equal(ref,d.double()))
        if name == "k28":
            d.fill_(float("nan"))
            api.k26c_launch(h)
            print("repeat max", (d-k28).abs().max().item())
            failed |= not torch.equal(d, k28)
for h in methods.values():
    api.k26c_close(h)
assert not failed
