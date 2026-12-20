#include "gemm.cuh"

static bool trial(k27::Kernel &p, int id, const __nv_bfloat16 *a, const __nv_bfloat16 *b,
                  float *c, int m, int k, int n, bool nt, int sms) {
    using namespace k26;
    int w = id%1000, mode = id/1000;
    if (nt || (w != 64 && w != 128) || m <= 0 || n <= 0 || k <= 0 || k%8 || n%8) return false;
    p.g = k27::grid(m,k,n,1,w,sms);
    if (p.g.tiles() > sms) return false;
    p.a = map_2d(a,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,m,k,128,64);
    p.b = map_2d(b,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,k,n,64,64);
    p.c = map_2d(c,CU_TENSOR_MAP_DATA_TYPE_FLOAT32,m,n,32,32);
    if (w == 64) {
        if (mode == 0) return k30::bind<64,9,0>(p);
        if (mode == 1) return k30::bind<64,8,0>(p);
        if (mode == 2) return k30::bind<64,9,16>(p);
        if (mode == 3) return k30::bind<64,8,16>(p);
    } else {
        if (mode == 0) return k30::bind<128,7,0>(p);
        if (mode == 1) return k30::bind<128,6,0>(p);
        if (mode == 4) return k30::bind<128,7,0,16>(p);
#define FIXED(S) if (p.g.steps == S) { \
    if (mode == 2) return k30::bind<128,7,S>(p); \
    if (mode == 3) return k30::bind<128,6,S>(p); \
    if (mode == 5) return k30::bind<128,7,S,16>(p); }
        FIXED(4)
        FIXED(6)
        FIXED(8)
        FIXED(16)
        FIXED(24)
#undef FIXED
    }
    return false;
}

#define EXPORT extern "C" __attribute__((visibility("default")))
EXPORT k30::Gemm *bind_short(int id, const __nv_bfloat16 *a, const __nv_bfloat16 *b, float *c,
                               int m, int k, int n, int nt) {
    auto *p = new k30::Gemm;
    if (!id) {
        static const auto groups = k26::l2_groups(k26::device_clusters());
        std::string why;
        if (p->init(a,b,c,m,k,n,nt,groups,&why)) {
            printf("K30 width %dx%dx%d/%d %d\n",m,k,n,nt,p->columns);
            if (p->packed) printf("K30 packed %dx%dx%d\n",m,k,n);
            return p;
        }
        fprintf(stderr,"%s\n",why.c_str());
    } else if (trial(p->compact,id,a,b,c,m,k,n,nt,k26::device_sms())) return p;
    delete p;
    return nullptr;
}
EXPORT int run_short(k30::Gemm *p) {
    p->run();
    return int(cudaGetLastError());
}
EXPORT void free_short(k30::Gemm *p) { delete p; }
