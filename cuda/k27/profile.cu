// The K26 profiler opens every method through the same ABI. Keep its cuBLAS
// choices and argument handling intact and add an owning handle for K27.
#define k26c_open base_open
#define k26c_launch base_launch
#define k26c_close base_close
#define k26c_time base_time
#include "../k26/capi.cu"
#undef k26c_open
#undef k26c_launch
#undef k26c_close
#undef k26c_time
#include "gemm.cuh"

namespace {
struct Extended : Handle {
    k27::Gemm kernel;
    Extended() { kind = 3; }
};
}

extern "C" {
void *k26c_open(const char *method, const void *a, const void *b, void *c, int m, int k, int n, int bt, char *msg, int len) {
    if (!starts(method,"k27")) return base_open(method,a,b,c,m,k,n,bt,msg,len);
    auto *h = new Extended;
    std::string why;
    if (!g_groups_done) {
        auto groups = k26::l2_groups(k26::device_clusters());
        if (groups.size() == 2) g_g0 = groups[0], g_g1 = groups[1];
        g_groups_done = true;
    }
    std::vector<std::vector<int>> groups;
    if (!g_g0.empty() && !g_g1.empty()) groups = {g_g0,g_g1};
    if (starts(method,"k27w")) {
        bool ok = false;
#define WAVE(NAME, P, V) if (!bt && !strcmp(method, NAME)) \
    ok = k27::setup<2,256,false,false,P,V>(h->kernel.compact,(const bf *)a,(const bf *)b,(float *)c,m,k,n,k26::device_sms())
        WAVE("k27w1", false, 1);
        WAVE("k27w2", false, 2);
        WAVE("k27w1p", true, 1);
        WAVE("k27w2p", true, 2);
#undef WAVE
        if (!ok) { delete h; return nullptr; }
        h->kernel.path = k27::Path::direct;
    } else if (starts(method,"k27:")) {
        K26Opt x;
        auto &g = h->kernel.general;
        if (!k26_options(method,x)) { delete h; return nullptr; }
        if (x.g2) x.o.groups = groups;
        if (!k27::columns(m,k,n,x.o,g.plan,x.o.head == 0,x.o.gap,&why) ||
            !k26::gemm_upload(g,bt,&why)) {
            delete h;
            put(msg,len,why);
            return nullptr;
        }
        if (x.st >= 0) g.args.stagger = x.st;
        if (x.pc >= 0) g.args.pace = x.pc;
        if (x.df >= 0) g.args.defer = x.df;
        h->kernel.path = k27::Path::mixed;
        h->kernel.maps = k26::make_maps((const bf *)a,(const bf *)b,(float *)c,m,n,k,bt);
    } else if (!h->kernel.init((const bf *)a,(const bf *)b,(float *)c,m,k,n,bt,groups,&why)) {
        delete h;
        put(msg,len,why);
        return nullptr;
    }
    printf("route %dx%dx%d/%d %d groups %zu %zu\n",m,k,n,bt,int(h->kernel.path),g_g0.size(),g_g1.size());
    return static_cast<Handle *>(h);
}

void k26c_launch(void *p) {
    Handle *h = static_cast<Handle *>(p);
    if (h->kind == 3) static_cast<Extended *>(h)->kernel.run();
    else base_launch(p);
}

double k26c_time(void *p, long count) {
    if (static_cast<Handle *>(p)->kind != 3) return base_time(p,count);
    cudaEventRecord(g_ev_a);
    for (long i = 0; i < count; ++i) k26c_launch(p);
    cudaEventRecord(g_ev_b);
    cudaEventSynchronize(g_ev_b);
    float ms;
    cudaEventElapsedTime(&ms,g_ev_a,g_ev_b);
    return 1000.0 * ms / count;
}

void k26c_close(void *p) {
    Handle *h = static_cast<Handle *>(p);
    if (h && h->kind == 3) {
        cudaDeviceSynchronize();
        delete static_cast<Extended *>(h);
    } else base_close(p);
}
}
