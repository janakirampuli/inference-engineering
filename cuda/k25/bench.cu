// Bench for kernel 25 on a B200: many sizes of C in one process, each checked against an FP64 product.
//
//   bench run <nn|nt> <sizes> <methods> [key=value]...
//   bench loop <nn|nt> <size> <k25 method> <count>     launches without cuBLAS (for Compute Sanitizer)
//   bench trace <nn|nt> <size> <k25 method>            where the cycles of a launch go (a build with -DK25_TRACE)
//
// nn: B is K x N row-major. nt: B is N x K row-major (C = A * B^T, the layout of a linear layer).
// sizes: MxKxN, separated by commas. methods, separated by commas:
//   blas    cublasGemmEx
//   lt      cublasLtMatmul with the fastest of the plans that its heuristic offers for the size
//   k22     kernel 22, the general kernel before this one (nn only)
//   k24     kernel 24 with its final setting (4096 x 4096 x 4096, nn only)
//   k25[:option]...   kernel 25. Options:
//       d<N>      how the tiles are dealt. Row by row: 4 whole tiles, 5 two clusters share a cut tile. Along the path:
//                 1 whole tiles, 2 two clusters share a cut tile, 3 every run may end in a cut. Without it: 4 or 5
//       q<N>      cuts are multiples of N steps      mp<N>  shortest piece in steps      xp<N>  most pieces of a tile
//       pieces<N>, head<N>   fewer tiles than clusters: pieces of a tile, and steps that the storing piece is shorter
//       mcg<N>    without d: tiles are cut only if the busiest cluster then has N steps less
//       tr<N>     1: the runs of tiles go down columns of C, 0: along rows
//       rm<N>     a piece that others wait for: 1 stores without pauses, 2 keeps its lines of C in L2, 3 both
//       p24       the plan of kernel 24 (with g2, 4096 x 4096 x 4096)
//       band<N>   rows of tiles in a band of the path (-1: all)
//       wave<N>   deal the path in waves of N whole tiles for each cluster. Chosen: 2 if A and B are above fit
//       chain     the pieces of a tile add one after the other      g2  two lists of clusters, by their half of L2
//       gap<N>, ru<N>   steps between the ends of two items, and until a set is used again
//       st<N>, pc<N>, df<N>   stagger and pause of the stores in cycles, and boxes that wait for the last copies
//       nolock, nonarrow, noov   without k in step, without narrow tiles, without shared steps
//       fit<N>    MiB of A and B above which the path in waves is chosen (320)      cl<N>  clusters
// keys: rounds=5 ms=120 warm=30 (milliseconds of a sample and of the launches before it) mode=0 (0 uniform, 1 signed)
//       before=2 after=3 (checked launches before and after the timing)
#include <cublas_v2.h>
#include <cublasLt.h>
#include <nvml.h>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "k25.cuh"
// kernels 22 and 24 for the comparison. Their macros (BM, BK, NT, SMEM_BYTES, ...) must come after k25.cuh
#include "../k24/k24.cuh"

using bf = __nv_bfloat16;
template <class T> static T *dalloc(size_t n) {
    T *p;
    CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
    return p;
}
__global__ void fill_k(bf *p, size_t n, unsigned seed, int mode) {
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    unsigned x = (unsigned)i + seed;
    x ^= x >> 16;
    x *= 0x7feb352d;
    x ^= x >> 15;
    x *= 0x846ca68b;
    x ^= x >> 16;
    float f = x * 0x1p-32f;
    if (mode == 1) f = 2 * f - 1;
    p[i] = __float2bfloat16(f);
}
__global__ void widen_k(const bf *in, double *out, size_t n) {
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i < n) out[i] = __bfloat162float(in[i]);
}
// counts[0]: elements outside the tolerance, counts[1]: the largest error (relative in mode 0)
__global__ void check_k(const float *out, const double *ref, size_t n, int *counts, int mode) {
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (i >= n) return;
    const double d = fabs(out[i] - ref[i]);
    const double tol = mode == 0 ? 1e-3 * fabs(ref[i]) + 1e-6 : 2e-3 + 5e-5 * fabs(ref[i]);
    if (!(d <= tol)) atomicAdd(counts, 1);
    const float err = mode == 0 ? (float)(d / (fabs(ref[i]) + 1e-30)) : (float)d;
    if (err > 0) atomicMax(counts + 1, __float_as_int(err));
}
static unsigned blocks_of(size_t n) { return (unsigned)((n + 255) / 256); }

static std::vector<std::string> split(const std::string &s, char sep) {
    std::vector<std::string> out;
    size_t a = 0;
    while (a <= s.size()) {
        size_t b = s.find(sep, a);
        if (b == std::string::npos) b = s.size();
        if (b > a) out.push_back(s.substr(a, b - a));
        a = b + 1;
    }
    return out;
}
static bool starts(const std::string &t, const char *p) { return t.rfind(p, 0) == 0; }

struct Data {
    int M = 0, K = 0, N = 0, bt = 0;
    bf *A = nullptr, *B = nullptr;
    float *C = nullptr;
    double *x = nullptr, *y = nullptr, *ref = nullptr;
    int *counts = nullptr;
    size_t a() const { return (size_t)M * K; }
    size_t b() const { return (size_t)K * N; }
    size_t c() const { return (size_t)M * N; }
};
struct Method {
    std::string name;
    std::function<void()> launch;
    std::function<void()> done; // frees what the method holds for this size
    bool ours = true;
    std::shared_ptr<k25::Gemm> g; // kernel 25 only
};

struct K25Opt {
    k25::Options o;
    int st = -1, pc = -1, df = -1, rm = -1;
    bool g2 = false, p24 = false;
};
// Reads the options of a k25 method. Returns false for an option that it does not know
static bool k25_options(const std::string &name, K25Opt &x) {
    k25::Options &o = x.o;
    std::vector<std::string> part = split(name, ':');
    for (size_t i = 1; i < part.size(); i++) {
        const std::string &t = part[i];
        if (t == "chain") o.chain = true;
        else if (t == "g2") x.g2 = true;
        else if (t == "p24") x.p24 = true;
        else if (t == "nolock") o.lockstep = false;
        else if (t == "nonarrow") o.narrow = false;
        else if (t == "noov") o.overlap = false;
        else if (starts(t, "band")) o.band = atoi(t.c_str() + 4);
        else if (starts(t, "wave")) o.wave = atoi(t.c_str() + 4);
        else if (starts(t, "pieces")) o.pieces = atoi(t.c_str() + 6);
        else if (starts(t, "head")) o.head = atoi(t.c_str() + 4);
        else if (starts(t, "mcg")) o.min_cut_gain = atoi(t.c_str() + 3);
        else if (starts(t, "gap")) o.gap = atoi(t.c_str() + 3);
        else if (starts(t, "fit")) o.fit_bytes = (double)atoi(t.c_str() + 3) * 1048576.0;
        else if (starts(t, "mp")) o.min_piece = atoi(t.c_str() + 2);
        else if (starts(t, "xp")) o.max_pieces = atoi(t.c_str() + 2);
        else if (starts(t, "ru")) o.reuse = atoi(t.c_str() + 2);
        else if (starts(t, "rm")) x.rm = atoi(t.c_str() + 2);
        else if (starts(t, "tr")) o.transpose = atoi(t.c_str() + 2);
        else if (starts(t, "st")) x.st = atoi(t.c_str() + 2);
        else if (starts(t, "pc")) x.pc = atoi(t.c_str() + 2);
        else if (starts(t, "df")) x.df = atoi(t.c_str() + 2);
        else if (starts(t, "cl")) o.clusters = atoi(t.c_str() + 2);
        else if (starts(t, "d")) o.deal = atoi(t.c_str() + 1);
        else if (starts(t, "q")) o.quantum = atoi(t.c_str() + 1);
        else return false;
    }
    return true;
}

// the plan of kernel 24 in the form of kernel 25, to run it with kernel 25's code
static bool plan_from_24(const Plan24 &p24, k25::Plan &p, std::string *why) {
    p = k25::Plan();
    p.M = p.N = p.K = 4096, p.tiles_m = p.tiles_n = 16, p.num_k = 64, p.clusters = K24_CLUSTERS;
    p.c.assign(K24_CLUSTERS, {});
    std::map<int, int> slot;
    for (int c = 0; c < K24_CLUSTERS; c++)
        for (uint32_t i = 0; i < p24.c[c].n; i++) {
            const It24 it = k24_item(p24.c[c].item[i]);
            k25::Item x{};
            x.row = (uint32_t)it.row, x.col = (uint32_t)it.col, x.s0 = (uint32_t)it.s0, x.len = (uint32_t)(it.e - it.s0);
            x.k0 = (uint32_t)it.k0, x.width = 256;
            if (it.mode) {
                if (!slot.count(it.tile)) {
                    const int n = (int)slot.size();
                    slot[it.tile] = n;
                }
                x.flag = (it.mode == 1 ? 1u << 4 : 1u) | (uint32_t)slot[it.tile] << 8;
            }
            p.c[c].push_back(x);
        }
    p.slots = (int)slot.size();
    p.deal = 24;
    for (auto &v : p.c) p.st.used_clusters += !v.empty();
    return k25::check_plan(p, why);
}

int main(int argc, char **argv) {
    const std::string cmd = argc > 1 ? argv[1] : "";
    if ((cmd != "run" && cmd != "loop" && cmd != "trace") || argc < 5) {
        fprintf(stderr, "see the top of bench.cu for the arguments\n");
        return 1;
    }
    const bool trace = cmd == "trace", loop = cmd == "loop" || trace;
#ifndef K25_TRACE
    if (trace) {
        fprintf(stderr, "bench trace needs a build with -DK25_TRACE\n");
        return 1;
    }
#endif
    const int bt = std::string(argv[2]) == "nt";
    const std::vector<std::string> sizes = split(argv[3], ','), names = split(argv[4], ',');
    int rounds = 5, mode = 0, before = 2, after = 3;
    double ms = 120, warm = 30;
    const int loop_count = loop && !trace && argc > 5 ? atoi(argv[5]) : 1;
    for (int i = 5; i < argc && !loop; i++) {
        const std::string kv = argv[i];
        const size_t eq = kv.find('=');
        if (eq == std::string::npos) { fprintf(stderr, "bad argument %s\n", kv.c_str()); return 1; }
        const std::string key = kv.substr(0, eq);
        const double v = atof(kv.c_str() + eq + 1);
        if (key == "rounds") rounds = (int)v;
        else if (key == "ms") ms = v;
        else if (key == "warm") warm = v;
        else if (key == "mode") mode = (int)v;
        else if (key == "before") before = (int)v;
        else if (key == "after") after = (int)v;
        else { fprintf(stderr, "bad key %s\n", key.c_str()); return 1; }
    }
    const int clusters = k25::device_clusters();
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("device: %s, %d SMs, L2 %d bytes, layout %s\n", prop.name, prop.multiProcessorCount, prop.l2CacheSize, bt ? "nt" : "nn");
    nvmlInit();
    nvmlDevice_t nvdev;
    nvmlDeviceGetHandleByIndex(0, &nvdev);
    auto sm_clock = [&]() {
        unsigned int clk = 0;
        nvmlDeviceGetClockInfo(nvdev, NVML_CLOCK_SM, &clk);
        return (double)clk;
    };
    auto watts = [&]() {
        unsigned int p = 0;
        nvmlDeviceGetPowerUsage(nvdev, &p);
        return p / 1000.0;
    };
    {
        unsigned int top = 0, limit = 0;
        nvmlDeviceGetMaxClockInfo(nvdev, NVML_CLOCK_SM, &top);
        nvmlDeviceGetPowerManagementLimit(nvdev, &limit);
        printf("device: highest SM clock %u MHz, power limit %.0f W\n", top, limit / 1000.0);
    }

    // the two groups of clusters, measured only if a method asks for them
    bool want_groups = false;
    for (const std::string &n : names) want_groups |= n == "k24" || n.find(":g2") != std::string::npos;
    std::vector<int> g0, g1;
    if (want_groups) {
        const std::vector<std::vector<int>> lists = k25::l2_groups(clusters, true);
        if (lists.size() == 2) g0 = lists[0], g1 = lists[1];
        printf("layout: %zu lists of clusters, of %zu and %zu\n", lists.size(), g0.size(), g1.size());
    }

    cublasHandle_t h = nullptr;
    cublasLtHandle_t lt = nullptr;
    const uint64_t ws_bytes = 64ull << 20;
    unsigned char *ws = nullptr;
    if (!loop) {
        CUBLAS_CHECK(cublasCreate(&h));
        CUBLAS_CHECK(cublasLtCreate(&lt));
        ws = dalloc<unsigned char>(ws_bytes);
    }
    CUDA_CHECK(cudaFuncSetAttribute(bf16gemm_22, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES));
    CUDA_CHECK(cudaFuncSetAttribute((bf16gemm_24<12, 2, 0>), cudaFuncAttributeMaxDynamicSharedMemorySize, (k24_smem_bytes<12>())));
    auto flags22 = dalloc<unsigned>(640), flags24 = dalloc<unsigned>(K24_FLAGS);
    CUDA_CHECK(cudaMemset(flags22, 0, 640 * 4));
    CUDA_CHECK(cudaMemset(flags24, 0, K24_FLAGS * 4));
    cudaEvent_t ev_a, ev_b;
    CUDA_CHECK(cudaEventCreate(&ev_a));
    CUDA_CHECK(cudaEventCreate(&ev_b));
    double host_us = 0; // host time per launch call of the last run()
    auto run = [&](const Method &m, long count) {
        CUDA_CHECK(cudaEventRecord(ev_a));
        const auto h0 = std::chrono::steady_clock::now();
        for (long i = 0; i < count; i++) m.launch();
        host_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - h0).count() / count;
        CUDA_CHECK(cudaEventRecord(ev_b));
        CUDA_CHECK(cudaEventSynchronize(ev_b));
        float t;
        CUDA_CHECK(cudaEventElapsedTime(&t, ev_a, ev_b));
        return 1000.0 * t / count;
    };
    auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v.empty() ? 0.0 : v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
    };

    bool all_ok = true;
    std::vector<std::string> failures;
    const auto t_start = std::chrono::steady_clock::now();
    for (const std::string &size : sizes) {
        Data d;
        d.bt = bt;
        if (sscanf(size.c_str(), "%dx%dx%d", &d.M, &d.K, &d.N) != 3 || d.M < 1 || d.K < 1 || d.N < 1) {
            fprintf(stderr, "bad size %s\n", size.c_str());
            return 1;
        }
        const int M = d.M, K = d.K, N = d.N;
        const auto t_size = std::chrono::steady_clock::now();
        d.A = dalloc<bf>(d.a()), d.B = dalloc<bf>(d.b()), d.C = dalloc<float>(d.c());
        fill_k<<<blocks_of(d.a()), 256>>>(d.A, d.a(), 123456789u, mode);
        fill_k<<<blocks_of(d.b()), 256>>>(d.B, d.b(), 123456789u + 16777216u, mode);
        CUDA_CHECK(cudaGetLastError());

        // ---- the methods for this size
        std::vector<Method> methods;
        cublasLtMatmulDesc_t op = nullptr;
        cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
        cublasLtMatmulPreference_t pref = nullptr;
        auto cand = std::make_shared<std::vector<cublasLtMatmulHeuristicResult_t>>(8);
        auto pick = std::make_shared<int>(-1);
        int found = 0;
        for (const std::string &name : names) {
            Method m;
            m.name = name;
            if (loop && (name == "blas" || name == "lt")) {
                fprintf(stderr, "bench loop does not start cuBLAS\n");
                return 1;
            }
            if (name == "blas") {
                m.ours = false;
                m.launch = [=]() {
                    const float one = 1, zero = 0;
                    CUBLAS_CHECK(cublasGemmEx(h, bt ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, d.B, CUDA_R_16BF, bt ? K : N, d.A,
                                              CUDA_R_16BF, K, &zero, d.C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
                };
            } else if (name == "lt") {
                m.ours = false;
                CUBLAS_CHECK(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
                if (bt) {
                    const cublasOperation_t t = CUBLAS_OP_T;
                    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &t, sizeof(t)));
                }
                CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lb, CUDA_R_16BF, bt ? K : N, bt ? N : K, bt ? K : N));
                CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&la, CUDA_R_16BF, K, M, K));
                CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lc, CUDA_R_32F, N, M, N));
                CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
                CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));
                if (cublasLtMatmulAlgoGetHeuristic(lt, op, lb, la, lc, lc, pref, 8, cand->data(), &found) != CUBLAS_STATUS_SUCCESS || found < 1) {
                    printf("skip %s %s: the heuristic of cuBLASLt offers no plan\n", size.c_str(), name.c_str());
                    continue;
                }
                m.launch = [=]() {
                    const float one = 1, zero = 0;
                    CUBLAS_CHECK(cublasLtMatmul(lt, op, &one, d.B, lb, d.A, la, &zero, d.C, lc, d.C, lc, &(*cand)[*pick].algo, ws, ws_bytes, 0));
                };
            } else if (name == "k22") {
                if (bt || N % 8 || K % 8) {
                    printf("skip %s %s: kernel 22 takes B as K x N with N and K multiples of 8\n", size.c_str(), name.c_str());
                    continue;
                }
                const int tiles_n = (N + 255) / 256, tiles = ((M + 255) / 256) * tiles_n, num_k = (K + 63) / 64;
                const int nc = std::min(tiles, clusters), left = tiles % nc;
                const int group = ((size_t)M * K + (size_t)K * N) * 2 > (size_t)96 * 1024 * 1024 ? 8 : 0;
                Sched sc;
                sc.split = (left > 0 && 2 * left <= nc && num_k >= 2) ? left : 0;
                sc.full_tiles = tiles - sc.split;
                sc.full_q = sc.full_tiles / nc;
                sc.full_r = sc.full_tiles % nc;
                sc.tiles_m = tiles / tiles_n;
                sc.inv_tiles_n = 1.0f / (float)tiles_n;
                sc.inv_band = group ? 1.0f / (float)(group * tiles_n) : 0.0f;
                if (tiles > (1 << 20)) {
                    printf("skip %s %s: too many tiles\n", size.c_str(), name.c_str());
                    continue;
                }
                const CUtensorMap a = make_map(d.A, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, M, K, BM, BK),
                                  b = make_map(d.B, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, K, N, BK, BOX_N),
                                  c = make_map(d.C, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, M, N, 32, 32);
                m.launch = [=]() { bf16gemm_22<<<2 * nc, NT, SMEM_BYTES>>>(a, b, c, M, K, N, flags22, group, sc); };
            } else if (name == "k24") {
                if (bt || M != 4096 || K != 4096 || N != 4096 || clusters != K24_CLUSTERS) {
                    printf("skip %s %s: kernel 24 is for 4096 x 4096 x 4096 with B as K x N\n", size.c_str(), name.c_str());
                    continue;
                }
                PlanOpt o;
                o.overlap = true, o.gap = 20, o.reuse = 0, o.gap_add = 0;
                auto plan = std::make_shared<Plan24>();
                memset(plan.get(), 0, sizeof(Plan24));
                std::string why;
                PlanStats ps;
                if (!k24_gen_chunk(*plan, {g0, g1}, o, &why) || !k24_check(*plan, true, &ps, &why)) {
                    fprintf(stderr, "plan of k24 failed: %s\n", why.c_str());
                    return 1;
                }
                const CUtensorMap a = make_map(d.A, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, M, K, 128, 64), b3 = make_b_map_4096(d.B),
                                  c = make_map(d.C, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, M, N, 32, 32);
                // st320:pc1300:df2:cy
                m.launch = [=]() {
                    bf16gemm_24<12, 2, 0><<<148, K24_NT, k24_smem_bytes<12>()>>>(a, b3, c, flags24, *plan, 320, 1300, 12, nullptr, 0, (2 << 4) | 128);
                };
            } else if (starts(name, "k25")) {
                K25Opt x;
                if (!k25_options(name, x)) {
                    fprintf(stderr, "bad option in %s\n", name.c_str());
                    return 1;
                }
                if (x.g2 && !g0.empty() && !g1.empty()) x.o.groups = {g0, g1};
                auto g = std::make_shared<k25::Gemm>();
                std::string why;
                bool made;
                if (x.p24) {
                    // kernel 24's plan, run by kernel 25: what differs from k24 is then only the code of the kernel
                    if (bt || M != 4096 || K != 4096 || N != 4096 || clusters != K24_CLUSTERS || g0.empty() || g1.empty()) {
                        printf("skip %s %s: the plan of kernel 24 is for 4096 x 4096 x 4096 with g2\n", size.c_str(), name.c_str());
                        continue;
                    }
                    PlanOpt po;
                    po.overlap = true, po.gap = 20, po.reuse = 0, po.gap_add = 0;
                    Plan24 p24;
                    memset(&p24, 0, sizeof p24);
                    made = k24_gen_chunk(p24, {g0, g1}, po, &why) && plan_from_24(p24, g->plan, &why) && k25::gemm_upload(*g, bt, &why);
                } else made = k25::gemm_init(*g, M, N, K, bt, x.o, &why);
                if (!made) {
                    printf("skip %s %s: %s\n", size.c_str(), name.c_str(), why.c_str());
                    continue;
                }
                if (x.st >= 0) g->args.stagger = x.st;
                if (x.pc >= 0) g->args.pace = x.pc;
                if (x.df >= 0) g->args.defer = x.df;
                if (x.rm >= 0) g->args.raise_mode = x.rm;
#ifdef K25_TRACE
                g->args.trace = dalloc<uint32_t>((size_t)g->blocks * 16);
#endif
                printf("plan %s %s: %s, stagger %d pause %d\n", size.c_str(), name.c_str(), k25::describe(g->plan).c_str(), g->args.stagger,
                       g->args.pace);
                const k25::Maps maps = k25::make_maps(d.A, d.B, d.C, M, N, K, bt);
                m.g = g;
                m.launch = [=]() { k25::gemm_launch(*g, maps); };
                m.done = [=]() { k25::gemm_free(*g); };
            } else {
                fprintf(stderr, "bad method %s\n", name.c_str());
                return 1;
            }
            methods.push_back(m);
        }

#ifdef K25_TRACE
        if (trace) {
            // Marks (cycles since the block started): 0 both blocks are there, 1 the copy thread starts, 2 it has asked
            // for all tiles, 3 the first tiles are in shared memory, 4 all products are issued, 5 the sums of the last
            // item are done, 6 its flag is there, 7 its stores are issued, 10 its flag is raised, 8 TMA has read the
            // last box, 9 all threads are done, 11 the tensor memory is given back
            const int L = 8, marks[] = {0, 1, 3, 2, 4, 5, 6, 7, 10, 8, 9, 11};
            for (auto &m : methods) {
                if (!m.g) continue;
                const int blocks = m.g->blocks;
                const size_t words = (size_t)blocks * 16;
                auto tr = dalloc<uint32_t>(words * (L + 1));
                CUDA_CHECK(cudaMemset(tr, 0, words * (L + 1) * 4));
                uint32_t *const scratch = m.g->args.trace;
                m.g->args.trace = tr + words * L;
                for (int i = 0; i < 300; i++) m.launch();
                CUDA_CHECK(cudaDeviceSynchronize());
                Method mm = m;
                const double us = run(mm, 2000);
                CUDA_CHECK(cudaDeviceSynchronize());
                for (int i = 0; i < L; i++) {
                    m.g->args.trace = tr + words * i;
                    m.launch();
                }
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaGetLastError());
                m.g->args.trace = scratch;
                std::vector<uint32_t> v(words * L);
                CUDA_CHECK(cudaMemcpy(v.data(), tr, words * L * 4, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaFree(tr));
                printf("trace %s %s: %.3f us per launch in a row of 2000, %d blocks\n", size.c_str(), m.name.c_str(), us, blocks);
                for (int j : marks) {
                    std::vector<double> x;
                    for (int i = 2; i < L; i++)
                        for (int b = 0; b < blocks; b++)
                            if (v[words * i + (size_t)b * 16 + j]) x.push_back(v[words * i + (size_t)b * 16 + j]);
                    if (x.empty()) continue;
                    std::sort(x.begin(), x.end());
                    printf("trace mark %2d: cycles min %7.0f  median %7.0f  max %7.0f  (%zu values)\n", j, x[0], x[x.size() / 2], x.back(), x.size());
                }
                // the launches on the clock of the device, in nanoseconds: from the first block that starts to the last that ends
                uint32_t end_before = 0;
                for (int i = 0; i < L; i++) {
                    const uint32_t t0 = v[words * i + 12];
                    int32_t first = 0, last = 0;
                    for (int b = 0; b < blocks; b++) {
                        if (!v[words * i + (size_t)b * 16 + 13]) continue; // a cluster without items
                        first = std::min(first, (int32_t)(v[words * i + (size_t)b * 16 + 12] - t0));
                        last = std::max(last, (int32_t)(v[words * i + (size_t)b * 16 + 13] - t0));
                    }
                    printf("trace launch %d: runs %d ns", i, last - first);
                    if (i) printf(", starts %d ns after the launch before it ended", (int32_t)(t0 + (uint32_t)first - end_before));
                    printf("\n");
                    end_before = t0 + (uint32_t)last;
                }
            }
            continue;
        }
#endif
        if (loop) {
            for (auto &m : methods) {
                CUDA_CHECK(cudaDeviceSynchronize());
                const auto l0 = std::chrono::steady_clock::now();
                for (int i = 0; i < loop_count; i++) m.launch();
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaGetLastError());
                printf("loop %s %s: %d launches done in %.3f ms\n", size.c_str(), m.name.c_str(), loop_count,
                       std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - l0).count());
            }
            continue;
        }

        // ---- the reference: the same product in FP64
        d.x = dalloc<double>(d.a()), d.y = dalloc<double>(d.b()), d.ref = dalloc<double>(d.c()), d.counts = dalloc<int>(2);
        widen_k<<<blocks_of(d.a()), 256>>>(d.A, d.x, d.a());
        widen_k<<<blocks_of(d.b()), 256>>>(d.B, d.y, d.b());
        {
            const double one = 1, zero = 0;
            CUBLAS_CHECK(cublasDgemm(h, bt ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &one, d.y, bt ? K : N, d.x, K, &zero, d.ref, N));
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaFree(d.x));
        CUDA_CHECK(cudaFree(d.y));
        // launches times: C is filled with a pattern, the method runs, and all of C is checked
        auto verify = [&](const Method &m, int launches, const char *when) {
            int bad_launches = 0;
            long bad = 0;
            float worst = 0;
            for (int i = 0; i < launches; i++) {
                CUDA_CHECK(cudaMemset(d.C, 0xff, d.c() * 4));
                m.launch();
                CUDA_CHECK(cudaMemset(d.counts, 0, 8));
                check_k<<<blocks_of(d.c()), 256>>>(d.C, d.ref, d.c(), d.counts, mode);
                int r[2];
                CUDA_CHECK(cudaMemcpy(r, d.counts, 8, cudaMemcpyDeviceToHost));
                float mx;
                memcpy(&mx, r + 1, 4);
                worst = std::max(worst, mx);
                bad += r[0];
                bad_launches += r[0] != 0;
            }
            printf("check %s %s %s: %d launches, %d with errors, %ld elements off, max %s error %.3g\n", when, size.c_str(), m.name.c_str(),
                   launches, bad_launches, bad, mode ? "abs" : "rel", worst);
            fflush(stdout);
            if (bad_launches) failures.push_back(size + " " + m.name + " " + when);
            return bad_launches == 0;
        };
        // the fastest plan of cuBLASLt for this size
        for (auto &m : methods)
            if (m.name == "lt") {
                double best = 1e30;
                int winner = -1;
                for (int i = 0; i < found; i++) {
                    if ((*cand)[i].state != CUBLAS_STATUS_SUCCESS) continue;
                    *pick = i;
                    const double e = run(m, 3);
                    const long c = std::min(20000L, std::max(3L, (long)(12000.0 / e)));
                    run(m, c);
                    double tr[3];
                    for (double &v : tr) v = run(m, c);
                    std::sort(tr, tr + 3);
                    if (tr[1] < best) best = tr[1], winner = i;
                }
                *pick = winner;
                printf("lt %s: plan %d of %d\n", size.c_str(), winner, found);
            }
        bool ok = true;
        for (auto &m : methods) ok &= verify(m, before, "before");

        // ---- timing: shuffled rounds. Each sample runs for about ms milliseconds, after warm milliseconds of the same method
        std::vector<double> est(methods.size());
        for (size_t i = 0; i < methods.size(); i++) {
            const double e = run(methods[i], 3);
            est[i] = run(methods[i], std::min(5000L, std::max(3L, (long)(4000.0 / e))));
        }
        std::mt19937 rng(4096);
        std::vector<int> order(methods.size());
        for (size_t i = 0; i < order.size(); i++) order[i] = (int)i;
        std::vector<std::vector<double>> t(methods.size()), clk(methods.size());
        const double flops = 2.0 * M * N * K;
        for (int j = 0; j < rounds && ok; j++) {
            std::shuffle(order.begin(), order.end(), rng);
            for (int i : order) {
                const long cw = std::min(200000L, std::max(2L, (long)(warm * 1000.0 / est[i])));
                const long c = std::min(400000L, std::max(3L, (long)(ms * 1000.0 / est[i])));
                run(methods[i], cw);
                const double us = run(methods[i], c);
                const double mhz = sm_clock(), w = watts();
                t[i].push_back(us);
                clk[i].push_back(mhz);
                printf("csv,%s,%d,%d,%d,%s,%d,%.4f,%.3f,%.0f,%.0f,%ld\n", bt ? "nt" : "nn", M, K, N, methods[i].name.c_str(), j, us, host_us, mhz, w, c);
            }
            fflush(stdout);
        }
        if (rounds && ok) {
            int ib = -1;
            for (size_t i = 0; i < methods.size(); i++)
                if (!methods[i].ours && (ib < 0 || median(t[i]) < median(t[ib]))) ib = (int)i;
            for (size_t i = 0; i < methods.size(); i++) {
                std::vector<double> r;
                for (int j = 0; j < rounds && ib >= 0; j++) r.push_back(t[i][j] / t[ib][j]);
                printf("sum %-20s %-28s %10.3f us %7.0f TFLOPS  time / fastest cuBLAS %.4f (%.4f to %.4f)  clock %4.0f MHz\n", size.c_str(),
                       methods[i].name.c_str(), median(t[i]), flops / median(t[i]) / 1e6, median(r),
                       r.empty() ? 0.0 : *std::min_element(r.begin(), r.end()), r.empty() ? 0.0 : *std::max_element(r.begin(), r.end()),
                       median(clk[i]));
            }
        }
        for (auto &m : methods)
            if (m.ours && after > 0) ok &= verify(m, after, "after");
        all_ok &= ok;

        CUDA_CHECK(cudaDeviceSynchronize());
        for (auto &m : methods)
            if (m.done) m.done();
        if (op) cublasLtMatmulDescDestroy(op);
        if (la) cublasLtMatrixLayoutDestroy(la);
        if (lb) cublasLtMatrixLayoutDestroy(lb);
        if (lc) cublasLtMatrixLayoutDestroy(lc);
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        CUDA_CHECK(cudaFree(d.A));
        CUDA_CHECK(cudaFree(d.B));
        CUDA_CHECK(cudaFree(d.C));
        CUDA_CHECK(cudaFree(d.ref));
        CUDA_CHECK(cudaFree(d.counts));
        const auto now = std::chrono::steady_clock::now();
        printf("done %s in %.1f s, %.1f s since the start\n", size.c_str(), std::chrono::duration<double>(now - t_size).count(),
               std::chrono::duration<double>(now - t_start).count());
        fflush(stdout);
    }
    if (loop) return 0;
    for (const std::string &f : failures) printf("FAILED %s\n", f.c_str());
    printf(all_ok ? "ALL CHECKS PASSED\n" : "CHECK FAILED\n");
    return all_ok ? 0 : 2;
}
