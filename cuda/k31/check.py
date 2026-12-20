"""Check addresses and the ldmatrix fragment layouts without renting a GPU."""
from itertools import product
from pathlib import Path
import runpy


def word(width, row, vec):
    return row*(width//8)+(vec ^ ((row//(64//width)) % (width//8)))


for m, n in [(32,16), (64,32)]:
    threads = m*n//8
    assert (m*8)%threads == (n*8)%threads == 0
    a = {word(64,r,v):(r,v) for r,v in product(range(m),range(8))}
    b = {word(n,r,v):(r,v) for r,v in product(range(64),range(n//8))}
    assert sorted(a) == list(range(m*8)) and sorted(b) == list(range(n*8))
    seen = set()
    for warp in range(threads//32):
        y, x = divmod(warp,n//16)
        for q in range(4):
            pa = [word(64,y*16+l%16,q*2+l//16) for l in range(32)]
            pb = [word(n,q*16+l%16,x*2+l//16) for l in range(32)]
            for addr in (pa,pb):
                for i in range(0,32,8):
                    assert len({v%8 for v in addr[i:i+8]}) == 8
            for lane, i, j in product(range(32),range(2),range(2)):
                r, c = 16*y+8*i+lane//4, 16*x+8*j+2*(lane%4)
                for h in (0,1):
                    assert a[pa[16*h+8*i+lane//4]] == (r,2*q+h)
                    for val in (0,1):
                        assert b[pb[16*j+8*h+2*(lane%4)+val]] == (16*q+8*h+2*(lane%4)+val,c//8)
                if q == 0:
                    seen.update(((r,c),(r,c+1)))
    assert seen == set(product(range(m),range(n)))
    print(m,n,"all fragments and output addresses passed")

for lane in range(32):
    src = 8*(lane%4)+lane//8
    for v in range(2):
        assert 2*(src+4*v)+(lane//4)%2 == (2*(lane%4)+v)*8+lane//4

for w in (32,128,256):
    seen = set()
    for rank,warp,lane,x in product(range(2),range(max(4,w//16)),range(32),range(min(32,w//2))):
        row = 64*rank+(warp%2)*32+lane
        col = (warp//4)*32+(warp%4//2)*(w//2)+x
        assert (row,col) not in seen
        seen.add((row,col))
    assert seen == set(product(range(128),range(w)))

for steps,stages in [(8,8),(16,16),(16,14),(32,10),(64,10)]:
    release = {(s%stages,(s//stages)&1,s+stages) for s in range(steps-stages)}
    wait = {(s%stages,(s//stages-1)&1,s) for s in range(stages,steps)}
    assert release == wait

sets = runpy.run_path(str(Path(__file__).with_name("bench.py")))["bench"].SETS
assert len(sets["changed"])+len(sets["rest"])==64
print("tiny shuffle, paired tiles, release phases and benchmark sets passed")
