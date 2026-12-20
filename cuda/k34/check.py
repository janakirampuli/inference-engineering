"""Enumerate the input slots and every output box in the selected kernels."""
from itertools import product


def check(m, k, n, h, width, writers, boxes):
    steps, rows, bw = k//64, h//2, width//4
    reuse = steps <= 8
    slots = steps*2 if reuse and width == 128 else 8
    left = steps if reuse else slots
    ready = slots if slots == 2*steps else slots*2
    end = (left*rows+slots*bw)*128
    assert end+4096*boxes*writers <= 224*1024 and ready+2 < 32
    assert rows*2*bw*4 <= end
    a = [None]*left
    releases = {}
    for s in range(steps*2):
        slot = s % slots
        if s >= slots:
            assert releases.pop(slot) == (s//slots-1) % 2
        if not reuse or s < steps:
            a[s % left] = s % steps
        assert a[s % left] == s % steps
        if s+slots < 2*steps:
            assert slot not in releases and slot+slots < ready
            releases[slot] = (s//slots) % 2
    assert not releases
    seen = set()
    for r, c, rank, t, warp, j in product(range(0,m,h), range(0,n,width), range(2),
                                            range(2), range(writers), range(rows*2*bw//(1024*writers))):
        y = (warp%4)*32
        x = (j*writers+warp)//4*32
        out = r+rank*rows+y%rows, c+x+t*2*bw+(y//rows)*bw
        if out[0]<m and out[1]<n:
            assert out not in seen
            seen.add(out)
    assert seen == set(product(range(0,m,32), range(0,n,32)))


def check_slim(steps, group):
    assert steps*10240 <= 224*1024
    seen = set()
    for r, c, rank, warp in product(range(4), range(16), range(2), range(4)):
        seen.add((r*128+rank*64+warp%2*32, c*32+warp//2*16))
    assert seen == set(product(range(0,512,32), range(0,512,16)))
    for rank in range(2):
        assert 5 << rank == sum(1 << (2*pair+rank) for pair in range(2))
        # Each peer sends either half the rows or a different K slice.
        height = 32*group
        copies = {(pair*height+i if group==1 else i, pair if group==2 else 0)
                  for pair in range(2) for i in range(height)}
        assert copies == set(product(range(64),range(group)))


if __name__ == "__main__":
    check(2048,512,2048,256,256,4,2)
    check(1024,1024,4096,256,256,4,1)
    check(2048,2048,2048,256,256,4,1)
    check(2048,4096,2048,256,256,4,1)
    check(512,512,2048,128,128,4,1)
    check(1000,512,1896,256,128,4,1)
    check(1024,256,1896,256,128,8,1)
    check_slim(8,2)
    check_slim(16,1)
    print("K34 buffers, phases and output coverage passed")
