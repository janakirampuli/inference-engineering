"""CPU layout checks for the B200 schedules."""
from itertools import product


def bands(rows, cols, band):
    tiles = [(y*band+x//2%band, x//(2*band), x%2)
             for x in range(cols*2*band) for y in range(rows//band)]
    assert sorted(tiles) == list(product(range(rows), range(cols), range(2)))


def waves(m, n, band, tail):
    rows, cols = m//256, n//256
    tiles = rows*cols
    cut = 0 if tail else tiles % 74
    assert tail or (tiles>=74 and cut<=37)
    result = []
    for pair in range(min(74, tiles)):
        lead = pair < 2*cut
        count = 2+(tiles-1-pair)//74 if tail else tiles//74+lead
        for t in range(count):
            narrow = t+2>=count if tail else lead and t==0
            idx = min(t,count-2) if tail else t-int(lead)
            tile = pair//2 if lead and narrow else cut+pair+74*idx
            row = tile//band//cols*band+tile%band
            col = tile//band%cols
            for half in ([pair%2 if cut else int(t+1==count)] if narrow else [0,1]):
                result.append((row,col,half))
    assert sorted(result) == list(product(range(rows),range(cols),range(2)))


def drain(count, steps, tail):
    seen = set()
    pending = set()
    for t in range(count):
        if t>=2 and t+1<count:
            pending.remove(t-2)
        if t+3<count:
            pending.add(t)
        for s in range(steps-tail if t+1==count else 0, steps):
            small = t>=count-2 and s>=steps-tail
            tile = min(t,count-2)
            for half in ([int(t+1==count)] if small else (0,1)):
                assert (tile,half,s) not in seen
                seen.add((tile,half,s))
    assert not pending and seen==set(product(range(count-1),range(2),range(steps)))


def resident():
    # Replay starts at the same slot. The rank selects the low bit of
    # the 64-column strip, the second 8 KiB in each slot the high bit.
    for tiles in (6,7):
        slots = {}
        for i in range(tiles*32):
            slots[i%6] = i
        for j in range(6):
            assert slots[(tiles*32+j)%6] == tiles*32-6+j
    for col in range(0,8192,256):
        offsets = [256*(col//128+half)+128*rank for half,rank in product(range(2),repeat=2)]
        assert [x//2 for x in offsets] == list(range(col,col+256,64))


def pipeline(steps, stages, group):
    releases = set()
    for i in range(steps//group):
        if i>=stages:
            releases.remove((i%stages, (i//stages-1)%2))
        if (i+stages)*group<steps:
            releases.add((i%stages, i//stages%2))
    assert not releases


def linear(width, steps, tail):
    stride = (128+width)*128
    # Track live inputs and stores in 4 KiB units.
    live = set()
    for s in range(steps-tail,steps):
        pos = s%5*stride
        live.update(range(pos,pos+16384,4096))
        live.update(range(pos+32768,pos+stride,4096))
    writes = set()
    for x in range(0,width,32):
        for warp in range(4):
            pos = x%128//32*stride+warp*4096+(16384 if x<128 else 0)
            assert pos not in writes and pos+4096<=5*stride
            if x<128:
                assert pos not in live
            writes.add(pos)
    assert len(writes)*4096==128*width*4


if __name__ == "__main__":
    waves(4096,4096,8,False)
    waves(8192,2048,4,False)
    waves(4096,8192,4,True)
    waves(8192,4096,2,True)
    for n in (3072,6144,7168,8192):
        waves(n,n,4 if n==8192 else 2,True)
    resident()
    linear(224,8,2)
    linear(192,24,3)
    for args in [(16,7,2),(32,7,2),(64,7,2),(128,7,2),(24,9,1),(112,9,2),(24,5,1)]:
        pipeline(*args)
    for boxes in (1,2):
        for warp in range(4):
            pending = []
            for count in (4,8,8):
                for j in range(count):
                    pos = 192*1024+(j%boxes*4+warp)*4096
                    assert pos not in pending and pos+4096<=224*1024
                    pending = ([pos] if boxes==2 else [])
    for grid in [(4,16,2),(8,8,2),(8,8,4),(12,6,4),(16,4,8),(8,9,8),(32,2,8),(5,14,5)]:
        bands(*grid)
    for width,n in [(240,2112),(144,576)]:
        cols = [x+j+i for x in range(0,n,width) for j in range(0,width,32)
                for i in range(16 if j+32>width else 32) if x+j+i<n]
        assert cols==list(range(n))
    for args in product(range(2,16),(32,48,64,96,112,128),(6,8,10)):
        drain(*args)
    print("Tile ownership, K phases and output coverage passed")
