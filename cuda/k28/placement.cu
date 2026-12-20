// Only the order of K26 queues changes. Use one binary and one L2 probe for all methods.
#define k26c_open original_open
#include "../k26/capi.cu"
#undef k26c_open
#include "placement.h"

extern "C" void *k26c_open(const char *method, const void *a, const void *b, void *c,
                            int m, int k, int n, int bt, char *msg, int len) {
    if (!starts(method,"place")) return original_open(method,a,b,c,m,k,n,bt,msg,len);
    auto *h = static_cast<Handle *>(original_open("k26:g2",a,b,c,m,k,n,bt,msg,len));
    if (!h) return nullptr;
    auto &g = h->g;
    k26::gemm_free(g);
    std::string why;
    int stride = atoi(method+6);
    if (g_g0.empty() || g_g1.empty() ||
        !k28::place(g.plan,{g_g0,g_g1},method[5]=='B',stride,&why) || !k26::gemm_upload(g,bt,&why)) {
        put(msg,len,"placement failed " + why);
        free_handle(h);
        return nullptr;
    }
    printf("%s groups %zu %zu\n", method,g_g0.size(),g_g1.size());
    return h;
}
