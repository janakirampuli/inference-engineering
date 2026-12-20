"""Check the modified FP32 epilogue addresses and graph benchmark configurations on CPU."""
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "k26"))
import dg_bench

# Swap-AB output stores are split into four disjoint 16x32 boxes.
for block_m in range(16, 257, 16):
    for valid_m in range(block_m - 15, block_m + 1):
        written = set()
        for i in range((valid_m + 15) // 16):
            stage = i % 2
            shared = set()
            for warp, lane, row in product(range(4), range(32), range(16)):
                addr = ((stage * 4 + warp) * 16 + row) * 32 + ((lane // 4) ^ (row % 8)) * 4 + lane % 4
                assert addr // 512 == stage * 4 + warp and addr not in shared
                shared.add(addr)
                if 16 * i + row < valid_m:
                    written.add((16 * i + row, warp * 32 + lane))
            assert len(shared) == 16 * 128
        assert len(written) == valid_m * 128

# Every lane's 32 consecutive values must go to the same eight swizzled vectors.
for lane in range(32):
    old = [(i * 4 + j, (i ^ (lane % 8)) * 4 + j) for i in range(8) for j in range(4)]
    new = [(x, (x // 4 ^ (lane % 8)) * 4 + x % 4) for x in range(32)]
    assert new == old

for stages, steps in product(range(1, 33), range(1, 130)):
    used = set()
    for block in range(4):
        for step in range(steps):
            slot = (block * steps + step) % stages
            if not block and step < stages:
                assert slot not in used
            used.add(slot)

for w, k in product((16, 32, 64), range(8, 513, 8)):
    steps = (k + 63) // 64
    assert 1 <= steps <= 8
    for bw in (w, 64):
        size = 16384 + bw * 128
        assert steps * size <= 192 * 1024 and size % 1024 == 0
        assert (2*bw*3)*16 + 16*bw*2 == size - 16384
    stride = min(w, 32) * 4
    stores = {lane*stride + 16*(j ^ ((lane*stride//128) & (stride//16-1)))
              for lane in range(32) for j in range(stride//16)}
    assert stores == set(range(0, 32*stride, 16))
    boxes = {(32 * (warp % 4), 32 * (warp // 4)) for warp in range(max(4,w // 8))}
    assert boxes == set(product(range(0, 128, 32), range(0, w, 32)))

for w, writers in [(192,8), (192,12), (192,24), (224,8), (224,16)]:
    size = (128+w)*128
    assert 5*size <= 220*1024
    offsets = [j*writers+warp for warp in range(writers) for j in range((w+8*writers-1)//(8*writers))
               if j*8*writers + (warp//4)*32 < w]
    assert sorted(offsets) == list(range(w//8))
    assert (1+max(offsets))*4096 <= 5*size

for w, merge, nt in product((64,128,192,224,256), (1,2,4), (False,True)):
    if (w == 128 and merge == 4) or (w > 128 and merge != 1):
        continue
    boxes = {(32 * (warp % 4), 64 * i + 32 * (warp // 4))
             for i in range((w+63)//64) for warp in range(8) if 64*i + 32*(warp//4) < w}
    assert boxes == set(product(range(0,128,32),range(0,w,32)))
    size = (128 + w)*128*merge
    slots = 192*1024 // size
    assert slots >= 2 and slots*size <= 192*1024
    for i in range(merge*4):
        a = (i//4)*1024 + 2*(i%4)
        b = (i//4)*(w*8) + 2*(i%4) if nt else i*128
        assert 16*a == (i//4)*16384 + (16*i%64)*2
        assert 16*b == ((i//4)*w*128 + (16*i%64)*2 if nt else 16*i*128)
    for k in range(64,8193,64):
        steps = (k + 64*merge - 1) // (64*merge)
        assert (steps-1)*64*merge < k <= steps*64*merge
        assert len({(s%slots, (s//slots)%2) for s in range(min(steps, 2*slots))}) == min(steps, 2*slots)

if len(sys.argv) > 1:
    bench_sizes = dg_bench.parse_sizes(sys.argv[1])
    assert len(set(bench_sizes)) == len(bench_sizes)
    for width in (int(v) for v in sys.argv[2:] if v != "direct"):
        for layout, m, k, n in bench_sizes:
            assert ((m+127)//128)*((n+width-1)//width) <= 148, (m,k,n,width)
            if width <= 32:
                assert layout == "nn" and k <= 512 and k%8 == n%8 == 0
                if "direct" in sys.argv:
                    assert m%128 == n%width == 0
            else:
                assert k%64 == 0 and n%(4 if layout == "nt" else 64) == 0
    print(len(bench_sizes), "unique products")
print("FP32 epilogue checks passed")
