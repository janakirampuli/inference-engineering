#include "queue.cuh"

struct Test : k28::Gemm {
    k30::Queues queues;
    bool packed;
};

#define EXPORT extern "C" __attribute__((visibility("default")))
EXPORT Test *bind_short(int id, const __nv_bfloat16 *a, const __nv_bfloat16 *b, float *c,
                        int m, int k, int n, int nt) {
    static const auto groups = k26::l2_groups(k26::device_clusters());
    auto *p = new Test;
    std::string why;
    p->packed = id != 0;
    if (!p->init(a,b,c,m,k,n,nt,groups,&why) || p->compact.run || p->previous.compact.run ||
        !k30::prepare(p->previous.general,p->queues)) {
        fprintf(stderr,"queue setup failed for %dx%dx%d %s\n",m,k,n,why.c_str());
        delete p;
        return nullptr;
    }
    return p;
}
EXPORT int run_short(Test *p) {
    if (p->packed) k30::enqueue(p->previous.general,p->previous.maps,p->queues,0);
    else p->run();
    return int(cudaGetLastError());
}
EXPORT double time_queue(Test *p, long count) {
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start);
    for (long i=0; i<count; ++i) {
        if (p->packed) k30::enqueue(p->previous.general,p->previous.maps,p->queues,0);
        else p->run();
    }
    cudaEventRecord(stop);
    float ms = 0;
    if (cudaGetLastError()!=cudaSuccess || cudaEventSynchronize(stop)!=cudaSuccess ||
        cudaEventElapsedTime(&ms,start,stop)!=cudaSuccess) ms = -1;
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    return ms*1000.0/count;
}
EXPORT void free_short(Test *p) { delete p; }
