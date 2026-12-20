#include "gemm.cuh"

static bool trial(k28::DirectKernel *p, int width, const __nv_bfloat16 *a, const __nv_bfloat16 *b, float *c,
                  int m, int k, int n, int nt) {
    int sms = k26::device_sms();
    if ((!nt && width == 16 && k28::setup<16>(*p,a,b,c,m,k,n,sms)) ||
        (!nt && width == 116 && k28::setup<16,16>(*p,a,b,c,m,k,n,sms)) ||
        (!nt && width == 132 && k28::setup<32,32>(*p,a,b,c,m,k,n,sms)) ||
        (!nt && width == 216 && k28::setup<16,16,true>(*p,a,b,c,m,k,n,sms)) ||
        (!nt && width == 232 && k28::setup<32,32,true>(*p,a,b,c,m,k,n,sms)) ||
        (!nt && width == 32 && k28::setup<32>(*p,a,b,c,m,k,n,sms)) ||
        (!nt && width == 64 && k28::setup<64>(*p,a,b,c,m,k,n,sms))) return true;
#define TRY(W,T) if (width == T*1000+W && (nt ? k28::batch_setup<W,T,true>(*p,a,b,c,m,k,n,sms) \
                                              : k28::batch_setup<W,T,false>(*p,a,b,c,m,k,n,sms))) return true
    TRY(64,1);
    TRY(64,2);
    TRY(64,4);
    TRY(128,1);
    TRY(128,2);
#undef TRY
    if (!nt) return false;
    switch (width) {
        case 1192: return k28::batch_setup<192,1,true>(*p,a,b,c,m,k,n,sms);
        case 1224: return k28::batch_setup<224,1,true>(*p,a,b,c,m,k,n,sms);
        case 1256: return k28::batch_setup<256,1,true>(*p,a,b,c,m,k,n,sms);
        case 2192: return k28::batch_setup<192,1,true,8,200>(*p,a,b,c,m,k,n,sms);
        case 3192: return k28::batch_setup<192,1,true,12,200>(*p,a,b,c,m,k,n,sms);
        case 4192: return k28::batch_setup<192,1,true,24,200>(*p,a,b,c,m,k,n,sms);
        case 2224: return k28::batch_setup<224,1,true,8,220>(*p,a,b,c,m,k,n,sms);
        case 3224: return k28::batch_setup<224,1,true,16,220>(*p,a,b,c,m,k,n,sms);
        default: return false;
    }
}

#define EXPORT extern "C" __attribute__((visibility("default")))
EXPORT k28::Gemm *bind_short(int width, const __nv_bfloat16 *a, const __nv_bfloat16 *b, float *c,
                             int m, int k, int n, int nt) {
    auto *p = new k28::Gemm;
    if (!width) {
        static const auto groups = k26::l2_groups(k26::device_clusters());
        std::string why;
        if (p->init(a,b,c,m,k,n,nt,groups,&why)) {
            printf("K28 route %dx%dx%d/%d %d\n",m,k,n,nt,int(p->path));
            return p;
        }
        fprintf(stderr, "%s\n",why.c_str());
    } else if (trial(&p->compact,width,a,b,c,m,k,n,nt)) return p;
    delete p;
    return nullptr;
}
EXPORT int run_short(k28::Gemm *p) {
    p->run();
    return int(cudaGetLastError());
}
EXPORT void free_short(k28::Gemm *p) { delete p; }
#undef EXPORT
