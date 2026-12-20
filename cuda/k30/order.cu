#include "../k26/k26.cuh"
#include "order.h"

struct Trial {
    k26::Gemm g{};
    k26::Maps maps{};
    ~Trial() { k26::gemm_free(g); }
};
#define EXPORT extern "C" __attribute__((visibility("default")))
EXPORT Trial *bind_short(int mode, const __nv_bfloat16 *a, const __nv_bfloat16 *b, float *c,
                         int m, int k, int n, int nt) {
    if (m != 4096 || n != 4096 || k26::device_sms() != 148) return nullptr;
    static const auto groups = k26::l2_groups(k26::device_clusters());
    auto *p = new Trial;
    k26::Options o;
    o.groups = groups;
    o.sms = 148;
    std::string why;
    if (!k30::order(p->g.plan,o,k,mode,&why) || !k26::gemm_upload(p->g,nt,&why)) {
        fprintf(stderr,"plan %d failed %s\n",mode,why.c_str());
        delete p;
        return nullptr;
    }
    p->maps = k26::make_maps(a,b,c,m,n,k,nt);
    return p;
}
EXPORT int run_short(Trial *p) {
    k26::gemm_launch(p->g,p->maps);
    return int(cudaGetLastError());
}
EXPORT void free_short(Trial *p) { delete p; }
