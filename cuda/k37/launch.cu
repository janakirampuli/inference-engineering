#include "wide.cuh"
#include "line.cuh"
#include "narrow.cuh"
#include "../k36/drain.cuh"

namespace k37 {
__attribute__((visibility("default")))
bool select(k27::Kernel &p,const BF *a,const BF *b,float *c,int m,int k,int n,bool nt) {
    if (!nt) return false;
    if (m==4096 && k==1536 && n==24576)
        return k36::direct<16,8,2,650,1536>(p,a,b,c,m,k,n);
    if (m!=128) return false;
    if (k==512 && n==32768) return setup_wide(p,a,b,c);
    if (k==1536 && n==24576) return setup_linear(p,a,b,c);
    if (k==2048 && n==7168) return setup_line<112,32>(p,a,b,c);
    if (k==7168 && n==4096) return setup_line<64,112>(p,a,b,c);
    return false;
}
} // namespace k37
