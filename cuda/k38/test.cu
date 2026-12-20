#include "gemm.cuh"

#define EXPORT extern "C" __attribute__((visibility("default")))
EXPORT k38::Gemm *bind_short(int id,const k31::BF *a,const k31::BF *b,float *c,
                             int m,int k,int n,int nt) {
    if (id) return nullptr;
    static const auto groups=k26::l2_groups(k26::device_clusters());
    auto *p=new k38::Gemm;
    std::string why;
    if (p->init(a,b,c,m,k,n,nt,groups,&why)) {
        printf("K38 path %dx%dx%d/%d %d\n",m,k,n,nt,p->selected38);
        return p;
    }
    fprintf(stderr,"%s\n",why.c_str());
    delete p;
    return nullptr;
}
EXPORT int run_stream(k38::Gemm *p,cudaStream_t stream) {
    p->run(stream);
    return int(cudaGetLastError());
}
EXPORT int run_short(k38::Gemm *p) { return run_stream(p,0); }
EXPORT void free_short(k38::Gemm *p) { delete p; }
