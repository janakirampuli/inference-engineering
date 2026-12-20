// Reuse K26's library calls, heuristic workspace and L2 probe without modifying its frozen source.
#include "../k26/capi.cu"
#include "gemm.cuh"
#include <memory>
#include <random>
#include <functional>
#include <numeric>

#define OK(f) do { auto err = (f); if (err != 0) { fprintf(stderr, "%s failed (%d)\n", #f, int(err)); exit(2); } } while(0)
template<typename T> T *buffer(size_t count) {
    T *ptr;
    OK(cudaMalloc(&ptr, count * sizeof(T)));
    return ptr;
}

__global__ void fill(bf *out, double *ref, unsigned len, unsigned seed, bool signs) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= len) return;
    unsigned x = i + seed;
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    bf v = __float2bfloat16(signs ? float(int(x)) * 0x1p-31f : float(x) * 0x1p-32f);
    out[i] = v;
    ref[i] = __bfloat162float(v);
}

__global__ void check(const float *out, const double *ref, int n, bool signs, unsigned *errors) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    double d = fabs(out[i] - ref[i]);
    double tol = signs ? .002 + .00005 * fabs(ref[i]) : .000001 + .001 * fabs(ref[i]);
    if (!(d <= tol)) atomicAdd(errors, 1u);
}

__global__ void sweep(const uint4 *p, unsigned *sink) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    uint4 v = p[i];
    unsigned r = v.x ^ v.y ^ v.z ^ v.w;
    for (int j = 16; j; j >>= 1) r ^= __shfl_xor_sync(0xffffffff, r, j);
    if (!(i & 31)) sink[i / 32] = r;
}

struct Method {
    std::string name;
    std::function<void()> call;
    Handle *handle = nullptr;
};

double median(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

int main(int argc, char **argv) {
    setbuf(stdout, nullptr);
    // rounds=0 checks the selected kernels on signed inputs, with no timing or libraries except Dgemm.
    if (argc < 3) return 1;
    int rounds = atoi(argv[1]);
    char msg[512];
    int version = k26c_init(msg, sizeof msg);
    if (version < 0) { puts(msg); return 1; }
    int sms = k26::device_sms();
    printf("SMs %d cuBLAS %d\n", sms, version);
    if (sms != 148) return 1;
    std::mt19937 rng(12016);
    uint4 *flush = nullptr;
    unsigned *sink = nullptr;
    bool event_flush = getenv("K27_EVENT_FLUSH") != nullptr;
    if (rounds && event_flush) {
        flush = buffer<uint4>(1 << 24);
        sink = buffer<unsigned>(1 << 19);
        OK(cudaMemset(flush, 0x43, 1 << 28));
    }
    for (int arg = 2; arg < argc; arg++) {
        auto parts = split(argv[arg], ',');
        int m, k, n, nt;
        if (parts.size() < 2 || sscanf(parts[0].c_str(), "%dx%dx%d/%d", &m, &k, &n, &nt) != 4) return 1;
        printf("case %s\n", argv[arg]);
        bf *a = buffer<bf>(m*k), *b = buffer<bf>(k*n);
        float *c = buffer<float>(m*n);
        double *x = buffer<double>(m*k), *y = buffer<double>(k*n), *ref = buffer<double>(m*n);
        unsigned *errors = buffer<unsigned>(1);
        auto inputs = [&](bool signs) {
            fill<<<(m*k+255)/256,256>>>(a, x, m*k, 12891u, signs);
            fill<<<(k*n+255)/256,256>>>(b, y, k*n, 1578318319u, signs);
            double one = 1, zero = 0;
            OK(cublasDgemm(g_blas, nt ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, n,m,k, &one,y,nt?k:n,x,k,&zero,ref,n));
        };
        inputs(!rounds);
        std::vector<Method> methods;
        auto add = [&](std::string name) {
            Handle *h = static_cast<Handle *>(k26c_open(name.c_str(), a,b,c,m,k,n,nt,msg,sizeof msg));
            if (!h) { puts(msg); exit(2); }
            if (h->kind == 2) printf("plan %s %s\n", name.c_str(), msg);
            methods.push_back({name, [h]{launch(*h);}, h});
        };
        if (rounds) {
            add("blas");
            add("lt");
            add("k26:g2");
            printf("groups %zu %zu\n",g_g0.size(),g_g1.size());
        }
        for (size_t j = 1; j < parts.size(); ++j) {
            auto name = parts[j];
            if (starts(name, "k26")) { add(name); continue; }
            if (name == "k27") {
                auto p = std::make_shared<k27::Gemm>();
                std::string why;
                std::vector<std::vector<int>> groups;
                if (!g_g0.empty() && !g_g1.empty()) groups = {g_g0,g_g1};
                if (!p->init(a,b,c,m,k,n,nt,groups,&why)) {
                    printf("init failed %s\n", why.c_str());
                    return 1;
                }
                printf("route %d\n", int(p->path));
                methods.push_back({name,[p]{p->run();}});
                continue;
            }
            if (starts(name, "head") || starts(name, "tail")) {
                k26::Options opt;
                if (!g_g0.empty() && !g_g1.empty()) opt.groups = {g_g0, g_g1};
                auto *h = new Handle;
                h->kind = 2;
                std::string why;
                if (!k27::columns(m,k,n,opt,h->g.plan,name[0]=='t',atoi(name.c_str()+4),&why) ||
                    !k26::gemm_upload(h->g,nt,&why)) {
                    printf("failed %s %s\n", name.c_str(), why.c_str());
                    return 1;
                }
                h->maps = k26::make_maps(a,b,c,m,n,k,nt);
                if (name.back() == 'u') {
                    h->g.args.stagger = h->g.args.pace = h->g.args.defer = 0;
                } else if (name.back() == 'd') h->g.args.defer = 0;
                h->has_plan = true;
                methods.push_back({name,[h]{launch(*h);},h});
                continue;
            }
            k27::Kernel p{};
            bool ok = false;
#define CASE(G,W,T) \
            if (name == #G "x" #W && nt == T) ok = k27::setup<G,W,T>(p,a,b,c,m,k,n,sms); \
            if (name == #G "x" #W "s" && nt == T) ok = k27::setup<G,W,T,true>(p,a,b,c,m,k,n,sms); \
            if (name == #G "x" #W "p" && nt == T) ok = k27::setup<G,W,T,false,true>(p,a,b,c,m,k,n,sms); \
            if (name == #G "x" #W "sp" && nt == T) ok = k27::setup<G,W,T,true,true>(p,a,b,c,m,k,n,sms)
            CASE(1,32,0);
            CASE(1,64,0);
            CASE(1,128,0);
            CASE(1,64,1);
            CASE(1,128,1);
            CASE(2,128,0);
            CASE(2,192,0);
            CASE(2,256,0);
            CASE(2,144,1);
            CASE(2,160,1);
            CASE(2,128,1);
            CASE(2,256,1);
#undef CASE
            if (!ok) { printf("unsupported %s\n",name.c_str()); return 1; }
            methods.push_back({name,[p]{p.run(p,0);}});
        }
        auto validate = [&](bool signs) {
            for (auto &v : methods) {
                OK(cudaMemset(c,0xff,m*n*4));
                v.call();
                OK(cudaGetLastError());
                OK(cudaMemset(errors,0,4));
                check<<<(m*n+255)/256,256>>>(c,ref,m*n,signs,errors);
                unsigned wrong;
                OK(cudaMemcpy(&wrong,errors,4,cudaMemcpyDeviceToHost));
                printf("check %s %s %u\n",v.name.c_str(),signs?"signed":"uniform",wrong);
                if (wrong || (v.handle && v.handle->status)) exit(3);
            }
        };
        validate(!rounds);
        if (rounds) {
            auto time = [&](Method &v, int count, bool cold) {
                if (cold) sweep<<<65536,256>>>(flush,sink);
                OK(cudaEventRecord(g_ev_a));
                for (int j = 0; j < count; j++) v.call();
                OK(cudaEventRecord(g_ev_b));
                OK(cudaEventSynchronize(g_ev_b));
                float ms;
                OK(cudaEventElapsedTime(&ms,g_ev_a,g_ev_b));
                if (v.handle && v.handle->status) exit(4);
                return 1000. * ms / count;
            };
            for (bool cold : {true,false}) {
                if (cold && !event_flush) continue;
                auto &lt = methods[1];
                int count = cold ? 1 : std::max(8, int((rounds >= 9 ? 8000 : 1800) / time(methods[0], 12, false)));
                auto measure = [&](Method &v, bool tune) {
                    if (!cold) {
                        int loop = tune ? std::max(3,count/4) : count;
                        time(v, std::max(3,loop/3),false);
                        return time(v,loop,false);
                    }
                    std::vector<double> samp;
                    for (int j = 0; j < (tune ? 3 : 7); j++) samp.push_back(time(v,1,true));
                    return median(samp);
                };
                std::vector<int> plans;
                std::vector<std::vector<double>> samples(lt.handle->found);
                for (int j = 0; j < lt.handle->found; j++)
                    if (k26c_set_plan(lt.handle,j) >= 0) plans.push_back(j);
                for (int t = 0; t < 5; ++t) {
                    shuffle(plans.begin(),plans.end(),rng);
                    for (int j : plans) {
                        k26c_set_plan(lt.handle,j);
                        samples[j].push_back(measure(lt,true));
                    }
                }
                int best = *std::min_element(plans.begin(),plans.end(),[&](int x,int y){return median(samples[x])<median(samples[y]);});
                k26c_set_plan(lt.handle,best);
                const char *mode = cold ? "flush" : "row";
                printf("lt %s %d/%zu\n",mode,best,plans.size());
                std::vector<int> order(methods.size());
                std::iota(order.begin(),order.end(),0);
                for (int r = -1; r < rounds; ++r) {
                    shuffle(order.begin(),order.end(),rng);
                    for (int i : order) {
                        auto &v = methods[i];
                        double us = measure(v,false);
                        if (r >= 0) printf("sample,%s,%s,%d,%s,%.5f,%d\n",parts[0].c_str(),mode,r,v.name.c_str(),us,k26c_clock());
                    }
                }
                validate(false);
            }
            inputs(true);
            validate(true);
        }
        for (auto &v : methods) if (v.handle) k26c_close(v.handle);
        OK(cudaFree(a)); OK(cudaFree(b)); OK(cudaFree(c));
        OK(cudaFree(x)); OK(cudaFree(y)); OK(cudaFree(ref)); OK(cudaFree(errors));
    }
    if (flush) { OK(cudaFree(flush)); OK(cudaFree(sink)); }
    puts("PASS");
}
