"""Host checks for the tile and shared memory layouts used by K38."""
from itertools import product


def transpose(k,n):
    pairs=band=1 if n==512 else 2
    width=n//32
    chunk=min(32,width)
    assert k//64*(8192+128*width)<=224*1024
    boxes=[]
    grid=range(16384//n*band),range(n//(128*band))
    for bx,by,w,part in product(*grid,range(4),range(width//chunk)):
        y=w*32
        pair=bx//2%pairs
        r=(bx//(2*pairs*band)*pairs+pair)*2*width+y//64*width+part*chunk
        col=(by*band+bx//(2*pairs)%band)*128+bx%2*64+y%64
        boxes.append((r,col))
    assert sorted(boxes)==list(product(range(0,512,chunk),range(0,n,32)))
    if pairs==2:
        for dst in range(4):
            senders=[src for src in range(4) if (5<<(src%2)) & (1<<dst)]
            assert senders==[dst%2,dst%2+2]
            assert [src//2*32+i for src in senders for i in range(32)]==list(range(64))


def waves(m,n,rows,band):
    width,strips=224,8
    skip=strips-1
    prefix=rows*strips
    m,n=m//256,n//256
    assert m%band==rows%band==0
    tiles=m*n+rows
    out=[]
    for pair in range(74):
        count=2+(tiles-1-pair)//74
        issued=0
        for t in range(count):
            tile=pair+74*min(t,count-2)
            if tile<prefix:
                r=tile//band//strips*band+tile%band
                x=tile//band%strips*width
                assert t<count-2
                w=width
            else:
                q=tile-prefix
                if q<m*(n-skip):
                    r=q//band//(n-skip)*band+q%band
                    x=(q//band%(n-skip)+skip)*256
                else:
                    q-=m*(n-skip)
                    r=rows+q//band//skip*band+q%band
                    x=q//band%skip*256
                x+=128*(t==count-1)
                w=128 if t>=count-2 else 256
            out.extend((r,j) for j in range(x,x+w,16))
            if t<count-1:
                prior=min(t,(prefix+73-pair)//74)
                for j in range((w+31)//32):
                    assert (j+prior)%2==issued%2
                    issued+=1
    assert sorted(out)==list(product(range(m),range(0,n*256,16)))


if __name__=="__main__":
    transpose(512,512)
    transpose(1024,512)
    transpose(512,2048)
    waves(6144,6144,16,2)
    waves(7168,7168,28,4)
    waves(4096,8192,6,2)
    print("Tile coverage, multicast ownership and store buffer parity passed")
