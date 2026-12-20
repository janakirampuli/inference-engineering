#include "transpose.cuh"
#include "../k34/split.cuh"
#include "../k36/drain.cuh"

namespace k38 {
__attribute__((visibility("default")))
bool select(k32::Shared &p,const BF *a,const BF *b,float *c,int m,int k,int n,bool nt) {
    if (nt) return false;
    if (m==512) {
        if (k==512 && n==512) return setup_transpose<512,512>(p,a,b,c);
        if (k==1024 && n==512) return setup_transpose<1024,512>(p,a,b,c);
        if (k==512 && n==2048) return setup_transpose<512,2048>(p,a,b,c);
    }
    if (m==1024 && k==1024 && n==4096)
        return k34::setup_split<256,256,16,4,32,1,1,false,false,375>(p,a,b,c,m,k,n);
    if (m==2048 && k==2048 && n==2048)
        return k34::setup_split<256,256,32,4,2,1,4,false,false,900>(p,a,b,c,m,k,n);
    if (m==4096 && k==2048 && n==8192)
        return k36::direct<2,8,2,750,2048,true>(p,a,b,c,m,k,n);
    if (m==k && k==n) {
        if (k==6144) return k36::direct<2,8,2,650,6144,true>(p,a,b,c,m,k,n);
        if (k==7168) return k36::direct<4,8,2,650,7168,true>(p,a,b,c,m,k,n);
    }
    return false;
}
} // namespace k38
