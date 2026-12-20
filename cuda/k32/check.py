"""Check ring slot phases and the two tensor memory layouts without a GPU."""
from itertools import product


for h,w in [(128,128),(128,256),(256,256),(256,144)]:
    rows = h//2
    width = w//2 if h==128 else w
    boxes = 4*((width+31)//32)
    seen = set()
    for rank,warp,x in product(range(2),range(4),range(0,width,32)):
        y = warp*32
        for dx in range(0, min(32,width-x),16):
            tile = rank*rows+y%rows, x+dx+(y//rows)*(w//2)
            assert tile not in seen
            seen.add(tile)
    assert seen == set(product(range(0,h,32),range(0,w,16)))
    group = 2 if w==128 else 1
    for steps in (4,8,16,24,32,40,64,112,128,256):
        slots = (224*1024)//((h+w)*64*group)
        assert 2*slots+1<32
        assert boxes*4096<=slots*(h+w)*64*group<=224*1024
        assert sorted(j*rows*8+i for j in range(group) for i in range(rows*8)) == list(range(rows*8*group))
        assert sorted(j*(w//2)*8+i for j in range(group) for i in range(w*4)) == list(range(w*4*group))
        steps //= group
        slot = phase = 0
        released = {}
        for s in range(steps):
            if s>=slots:
                assert released.pop(slot) == (phase^1,s-slots)
            assert (slot,phase) == (s%slots,(s//slots)%2)
            if s+slots<steps:
                released[slot] = phase,s
            slot += 1
            if slot==slots:
                slot = 0
                phase ^= 1
        assert not released

targets = []
for rank in range(4):
    mask = 5 << (rank%2)
    targets += [(dest,rank//2) for dest in range(4) if mask & (1<<dest)]
assert sorted(targets) == list(product(range(4),range(2)))

for m,k,n,h in [(1001,1008,1000,128),(4096,4096,136,128),
                (1000,512,1896,256),(1024,256,1896,256)]:
    steps = (k+63)//64
    rows = h//2
    assert steps%2==0 and ((m+h-1)//h)%2==0 and n%8==0
    assert min(14,steps)*(h+128)*64<=224*1024
    stores = set()
    for rank,warp,i in product(range(4),range(h//32),range(0,64,8)):
        y = warp%4*32
        tile = rank*rows+y%rows, (warp//4+y//rows)*64+i
        assert tile not in stores
        stores.add(tile)
    assert stores == set(product(range(0,2*h,32),range(0,128,8)))
print("ring phases, shared memory limits, multicast and output tile coverage passed")
