#include "choose.h"
#include "../k27/tiles.h"
#include <cassert>
#include <cstdio>
#include <random>

int main() {
    std::mt19937 rng(148);
    int used = 0;
    for (int i=0; i<100000; ++i) {
        int m = 1+rng()%3072;
        int n = 8*(1+rng()%768);
        int k = 128*(1+rng()%16);
        if (i%2) m = (m+127)/128*128, n = (n+63)/64*64;
        assert(!k30::width(m,k,n,true,148) && !k30::width(m,k,n,false,132));
        int w = k30::width(m,k,n,false,148);
        if (!w) continue;
        ++used;
        auto g = k27::grid(m,k,n,1,w,148);
        assert(g.tiles() == g.workers && g.workers <= 148);
        assert((g.cols-1)*w < n && g.cols*w >= n && (g.rows-1)*128 < m && g.rows*128 >= m);
        assert(g.steps*64 == k);
        if (w == 64) assert(k==1024 && !(n%64) && !(m%128));
        else assert(w==128 && (k==256 || k==384 || k==512 || k==1024 || k==1536));
    }
    assert(k30::width(1024,256,1896,false,148) == 128);
    assert(k30::width(1024,1024,1024,false,148) == 64);
    assert(!k30::width(1001,1008,1000,false,148));
    assert(!k30::width(4096,4096,4096,false,148));
    assert(!k30::width(2147483647,512,2147483640,false,148));
    printf("%d selected grids passed\n",used);
}
