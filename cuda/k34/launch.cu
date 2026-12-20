#include "split.cuh"
#include "slim.cuh"

namespace k34 {
// Build the new kernels separately so they can be retuned without
// recompiling the fallback kernels.
__attribute__((visibility("default")))
bool select(k27::Kernel &p,const __nv_bfloat16 *a,const __nv_bfloat16 *b,float *c,int m,int k,int n) {
    if (m==2048 && n==2048) {
        if (k==512)  return setup_split<256,256,8,4,16,2>(p,a,b,c,m,k,n);
        if (k==2048) return setup_split<256,256,32,4,2>(p,a,b,c,m,k,n);
        if (k==4096) return setup_split<256,256,64,4,8>(p,a,b,c,m,k,n);
    }
    if (m==1024 && k==1024 && n==4096) return setup_split<256,256,16,4,32>(p,a,b,c,m,k,n);
    if (m==512 && k==512 && n==2048) return setup_split<128,128,8,4,16>(p,a,b,c,m,k,n);
    if (m==512 && k==512 && n==512) return setup_slim<8,2>(p,a,b,c,m,k,n);
    if (m==512 && k==1024 && n==512) return setup_slim<16,1>(p,a,b,c,m,k,n);
    if (m==1000 && k==512 && n==1896) return setup_split<256,128,8,4,16>(p,a,b,c,m,k,n);
    if (m==1024 && k==256 && n==1896) return setup_split<256,128,4,8,8>(p,a,b,c,m,k,n);
    return false;
}
} // namespace k34
