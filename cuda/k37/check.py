"""Check input reuse, barrier phases and exact output coverage on the host."""
from itertools import product


def ring(count, slots):
    released = set()
    for i in range(count):
        slot, phase = i%slots, (i//slots)%2
        if i>=slots:
            released.remove((slot, phase^1))
        if i+slots<count:
            released.add((slot, phase))
    assert not released


def line(width, steps):
    half = width//2
    slots = 224*1024//((64+half)*256)
    assert slots==(9 if width==64 else 7)
    ring(steps//2, slots)
    piece = 32 if half==32 else 16
    boxes, out = set(), set()
    for warp, x in product(range(4), range(0,half,piece)):
        size = min(piece, half-x)
        offset = (4*x+warp*size)*32
        for lane,j in product(range(32),range(size//4)):
            i = offset+lane*size+4*(j^((lane*size//32)&(size//4-1)))
            assert i not in boxes
            boxes.add(i)
            for side in range(2):
                out.add((64*side+32*(warp%2)+lane, half*(warp//2)+x+4*j))
    assert boxes==set(range(0,128*half,4))
    assert out==set(product(range(128),range(0,width,4)))


def wide():
    ring(16,5)
    end = (8+5)*16384
    assert end+4*4096==224*1024
    assert 96*128*4<=8*16384
    cols = []
    for block in range(147):
        a = {}
        for i in range(16):
            if i<8:
                a[i] = i*64
            assert a[i%8]==i%8*64
        for offset,width in [(0,128),(128,96)]:
            cols.extend(224*block+offset+x for x in range(width))
    assert [x for x in cols if x<32768]==list(range(32768))


def narrow():
    ring(24,6)
    stride = (128+168)*128
    assert stride*6==222*1024
    cols = [b*168+x for b in range(147) for x in range(168)]
    assert [x for x in cols if x<24576]==list(range(24576))
    stores = set()
    for x,w in product(range(0,168,32),range(4)):
        start = (x%128//32)*stride+w*4096+(16384 if x<128 else 0)
        size = 32*4*min(32,168-x)
        if x<128:
            assert 16384<=start%stride and start%stride+size<=32768
        region = set(range(start,start+size,16))
        assert not stores.intersection(region)
        stores.update(region)
    assert len(stores)*16==128*168*4


def persistent():
    outputs = []
    for pair in range(74):
        count = 2+(16*96-1-pair)//74
        ring((count-1)*24+8,6)
        for t in range(count):
            tile = pair+74*min(t,count-2)
            row, col = tile%16, tile//16
            halves = [int(t==count-1)] if t>=count-2 else [0,1]
            outputs.extend((row,col,h) for h in halves)
    assert sorted(outputs)==list(product(range(16),range(96),range(2)))


if __name__=="__main__":
    wide()
    narrow()
    line(112,32)
    line(64,112)
    persistent()
    print("K37 schedules, shared stores and output coverage passed")
