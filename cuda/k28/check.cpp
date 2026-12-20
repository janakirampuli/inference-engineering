#include "choose.h"
#include <cassert>
#include <climits>
#include <cstdio>
#include <initializer_list>

int main() {
    using namespace k28;
    assert(choose(4096,4096,4096,false,148) == Path::previous);
    assert(choose(512,512,512,false,148) == Path::nn16);
    assert(choose(512,512,512,false,132) == Path::previous);
    assert(choose(512,512,1024,false,148) == Path::nn32);
    assert(choose(128,1536,24576,true,148) == Path::nt192);
    assert(choose(128,512,32768,true,148) == Path::nt224);
    assert(choose(1024,1536,4096,true,148) == Path::previous);
    int count = 0;
    for (int m : {1,127,128,129,256,300,384,512,1024,18944,18945,INT_MAX})
    for (int n=4; n<=34000; n+=4)
    for (int k : {8,128,136,200,256,512,520,576,1536,2048,4096})
    for (bool nt : {false,true}) {
        Path path = choose(m,k,n,nt,148);
        if (path == Path::previous) continue;
        bool wide = path == Path::nt192 || path == Path::nt224;
        assert(nt == wide);
        assert(k % (wide ? 64 : 8) == 0 && k <= (wide ? 2048 : 512));
        int w = path == Path::nn16 ? 16 : path == Path::nn32 ? 32 : path == Path::nt192 ? 192 : 224;
        assert(((m+127L)/128)*((n+w-1)/w) <= 148);
        ++count;
    }
    printf("%d one-wave grids checked\n", count);
}
