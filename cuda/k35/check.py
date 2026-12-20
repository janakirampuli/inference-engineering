"""Check the persistent schedule and output scratch layout on CPU."""
from itertools import product


def check(k):
    stages, width, writers = 7, 224, 4
    cols = 7168//width
    ring = stages*(128+width//2)*128
    assert ring + writers*4096 == 226*1024
    seen = set()
    counts = set()
    for first in range(74):
        count = (16*cols-1-first)//74+1
        counts.add(count)
        for t in range(count):
            tile = first+74*t
            rc = divmod(tile, cols)
            assert rc not in seen
            seen.add(rc)
    assert seen == set(product(range(16), range(cols)))
    assert counts == {6,7}
    for count in counts:
        slot = phase = 0
        finished = {}
        for t in range(count):
            if t >= 2:
                assert finished.pop(t%2) == (t//2-1)%2
            for s in range(k//64):
                step = t*(k//64)+s
                assert slot == step%stages and phase == (step//stages)%2
                slot += 1
                if slot == stages:
                    slot = 0
                    phase ^= 1
            if t+2 < count:
                finished[t%2] = t//2%2
        assert not finished
        output = set()
        for warp in range(writers):
            for t in range(count):
                for j in range(width//32):
                    box = j*writers+warp
                    if t+1 == count:
                        assert (box+1)*4096 <= ring
                    else:
                        assert ring+(warp+1)*4096 <= 226*1024
                    output.add((t,box//4,warp))
        assert output == set(product(range(count),range(width//32),range(4)))


if __name__ == "__main__":
    for k in (2048,16384):
        check(k)
    band = [(2*y+x//2%2, x//4, x%2) for y in range(4) for x in range(32)]
    assert sorted(band) == list(product(range(8), range(8), range(2)))
    print("K35 tile coverage, barrier phases, output buffers and row bands passed")
