// Bench for kernel 24 at 4096 cubed on a B200. It follows Codex's bench_4096.cu: device-side fill, a check of
// all of C against FP64 cublasDgemm, and shuffled rounds with a warm-up before each sample.
//
//   bench <rounds> <launches> <mode 0=uniform 1=signed 2=integer 3=zero> <methods> [seconds of the long pass]
//   bench loop <method> <count>            launches one method count times (for Nsight Compute)
//
//   bench mma                              how fast one thread can issue products (a probe, no data)
//   bench hold                             watts of the GPU while all SMs wait without work, for several ways to wait
//   bench parts                            probes: the rate of the tensor cores, reads of tensor memory, looks at a barrier
//   bench pace                             what sets the pace of the thread that issues the products
//
// methods, separated by commas: blas, lt, k22, k23, k23t (kernel 23 with the light trace), or a kernel 24 spec
//   <e1|e2>:<rr|chunk>[:option]...      e1: one item per step, e2: up to two. e1:rr:st350:pc700 is kernel 23
//   options: g2   two lists of clusters, by the half of the L2 cache that their SMs use (measured at the start)
//            gx   two lists of the same sizes that ignore the halves (control)
//            sw   the second list gets the top of C     tr   deal the tiles column by column
//            ov   overlap of items   gap<N>   steps between the ends of two items   ru<N>, ga<N>   steps until a set is
//                 used again, after a storing and after an adding item   qs   the adding piece is the second item
//            st<N>, pc<N>   nanoseconds of the stagger between warps and of the pause between stores
//            un<N>   units of 16 KB in the ring of tiles (12)
//            lt      the build with the light trace (a few clock readings for every item)
//            uf<N>   write-out without stagger and pauses for: 1 storing pieces, 2 adding pieces, 3 both
//            nc      with ov: only items in the same rows of C share steps (the plan before pairs in columns)
//            df<N>   the last N boxes (of 4, default 4) of each warp of a cluster's second to last item wait until its
//                    copy thread has asked for all tiles
//            bb      the boxes of a cluster's last item go out one by one as they are read, as in kernel 23
//            cy      st and pc are cycles of the SM's clock and not nanoseconds (the kernel measures the clock)
//            ka<N>   the copies of A with a k step below N (0 to 64) tell L2 to drop their lines last, so these lines
//                    stay in L2 between launches. L2 sets aside room for such lines (see K24_L2P in main)
//            kb<N>   the same for the copies of B
//            el      ka64:kb64. These three: e2 without lt, dbg
//            dbg<N>  the build with switches, added up: 1 trace of cycle counts, 2 no loads of A and B, 4 no stores
//                    to C, 8 loads only in the first 6 steps, 16 no products
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_profiler_api.h>
#include <nvml.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <string>
#include <vector>
#include "k24.cuh"
#include "k23t.cuh"
#include "probes.cuh"

constexpr int D = 4096, L = D * D;
using bf = __nv_bfloat16;
template <class T> T *alloc(size_t n = L) {
    T *p;
    CUDA_CHECK(cudaMalloc(&p, n * sizeof(T)));
    return p;
}
struct Set {
    bf *A = alloc<bf>(), *B = alloc<bf>();
    float *C = alloc<float>();
    CUtensorMap a = make_map(A, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, D, D, 128, 64),
                b = make_map(B, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, D, D, 64, 64), b3 = make_b_map_4096(B),
                c = make_map(C, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, D, D, 32, 32);
};
__global__ void fill(bf *p, unsigned seed, int mode) {
    int i = blockIdx.x * 256 + threadIdx.x;
    unsigned x = i + seed;
    x ^= x >> 16;
    x *= 0x7feb352d;
    x ^= x >> 15;
    x *= 0x846ca68b;
    x ^= x >> 16;
    float f = x * 0x1p-32f;
    if (mode == 1) f = 2 * f - 1;
    if (mode == 2) f = (int)(x % 7) - 3;
    if (mode == 3) f = 0;
    p[i] = __float2bfloat16(f);
}
__global__ void widen(const bf *in, double *out) {
    int i = blockIdx.x * 256 + threadIdx.x;
    out[i] = __bfloat162float(in[i]);
}
// counts[0]: elements whose bits differ from original, counts[1]: elements outside the tolerance, counts[2]: largest error
__global__ void check(const float *out, const double *ref, const float *original, int *counts, int mode) {
    int i = blockIdx.x * 256 + threadIdx.x;
    double d = fabs(out[i] - ref[i]);
    if (original && __float_as_int(out[i]) != __float_as_int(original[i])) atomicAdd(counts, 1);
    double tol = mode == 0 ? 1e-3 * fabs(ref[i]) : mode == 1 ? 2e-3 + 5e-5 * fabs(ref[i]) : 0;
    if (!(d <= tol)) atomicAdd(counts + 1, 1);
    float err = mode == 0 ? d / fabs(ref[i]) : d;
    if (err > 0) atomicMax(counts + 2, __float_as_int(err));
}

// ---- probes of the layout: the SM of every block, and which blocks share a half of the L2 cache
#define PROBE_SMEM (6 * 32768 + 8 * 4096 + 1024)
__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(NT) who(uint32_t *out) {
    extern __shared__ uint8_t smem[];
    if (threadIdx.x == 0) {
        smem[0] = 1;
        uint32_t r;
        asm volatile("mov.u32 %0, %%smid;" : "=r"(r));
        out[blockIdx.x] = r;
    }
}
// warp 0 of block b reads n lines of 128 bytes one after the other in each of its slots. The address of a read
// depends on the value read before it, so the time of a slot is n times the latency of a read
__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(NT)
lat(const uint8_t *base, const uint32_t *first, int slots, uint32_t slot_stride, int n, uint32_t zmask, uint32_t *out) {
    extern __shared__ uint8_t smem[];
    if (threadIdx.x >= 32) return;
    uint32_t f = first[blockIdx.x];
    if (f == 0xFFFFFFFFu) return;
    for (int s = 0; s < slots; s++) {
        uint32_t idx = f + s * slot_stride + threadIdx.x * 16;
        uint64_t t0, t1;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
        for (int i = 0; i < n; i++) {
            uint32_t v = *(const volatile uint32_t *)(base + (size_t)idx * 128);
            idx += 1 + (v & zmask);
        }
        t1 = t0;
        if (idx != 0xFFFFFFFFu) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
        if (threadIdx.x == 0) out[blockIdx.x * slots + s] = (uint32_t)(t1 - t0);
    }
}
static std::vector<uint32_t> probe_smid() {
    auto d = alloc<uint32_t>(148);
    who<<<148, NT, PROBE_SMEM>>>(d);
    CUDA_CHECK(cudaGetLastError());
    std::vector<uint32_t> h(148);
    CUDA_CHECK(cudaMemcpy(h.data(), d, 148 * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d));
    return h;
}
// group[b] = 0 if block b reads lines that block 0 has just read as fast as block 0 does, else 1
static std::vector<int> probe_groups() {
    const size_t region = (size_t)148 * 512 * 128;
    auto R = alloc<uint8_t>(region);
    auto first = alloc<uint32_t>(148);
    auto out = alloc<uint32_t>(148 * 148);
    std::vector<uint32_t> f(148, 0xFFFFFFFFu), o(148);
    f[0] = 0;
    CUDA_CHECK(cudaMemcpy(first, f.data(), 148 * 4, cudaMemcpyHostToDevice));
    lat<<<148, NT, PROBE_SMEM>>>(R, first, 148, 512, 16, 0, out);
    for (int b = 0; b < 148; b++) f[b] = b * 512;
    CUDA_CHECK(cudaMemcpy(first, f.data(), 148 * 4, cudaMemcpyHostToDevice));
    lat<<<148, NT, PROBE_SMEM>>>(R, first, 1, 0, 16, 0, out);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(o.data(), out, 148 * 4, cudaMemcpyDeviceToHost));
    uint32_t lo = *std::min_element(o.begin(), o.end()), hi = *std::max_element(o.begin(), o.end());
    std::vector<int> g(148);
    for (int b = 0; b < 148; b++) g[b] = o[b] > (lo + hi) / 2;
    printf("probe: latency of a warm line, ns per read: fastest %u, slowest %u\n", lo / 16, hi / 16);
    CUDA_CHECK(cudaFree(R));
    CUDA_CHECK(cudaFree(first));
    CUDA_CHECK(cudaFree(out));
    return g;
}

template <int NBA, int DBG, int HINT = 0>
static void launch24(Set &s, unsigned *flags, const Plan24 &p, int st, int pc, int units, uint32_t *trace, int dbg, int opt) {
    bf16gemm_24<12, NBA, DBG, HINT><<<148, K24_NT, k24_smem_bytes<12>()>>>(s.a, s.b3, s.c, flags, p, st, pc, units, trace, dbg, opt);
}
#define MMA_PROBE_SMEM (2 * K24_UNIT + 2048)

// Prints what the trace of the last launch of a method says. All numbers are cycles of the SM clock
static void report_trace(const std::string &name, const uint32_t *dev, const Plan24 &plan, double us, double mhz) {
    std::vector<uint32_t> h((size_t)148 * K24_TRACE);
    CUDA_CHECK(cudaMemcpy(h.data(), dev, h.size() * 4, cudaMemcpyDeviceToHost));
    auto T = [&](int b, int i) { return h[(size_t)b * K24_TRACE + i]; };
    auto d = [](uint32_t a, uint32_t b) { return (double)(int32_t)(a - b); };
    auto pct = [](std::vector<double> v, double q) {
        std::sort(v.begin(), v.end());
        return v.empty() ? 0.0 : v[std::min(v.size() - 1, (size_t)(q * v.size()))];
    };
    auto med = [&](const std::vector<double> &v) { return pct(v, 0.5); };
    auto mx = [](const std::vector<double> &v) { return v.empty() ? 0.0 : *std::max_element(v.begin(), v.end()); };
    auto mn = [](const std::vector<double> &v) { return v.empty() ? 0.0 : *std::min_element(v.begin(), v.end()); };
    const int G = 8, NG = 32;
    std::vector<double> span, entry, end, skew, head, tail, stream, steps, endwait, endsync, wo[K24_MAXI][4];
    double g_step[NG] = {}, g_issue[NG] = {}, g_wait[NG] = {}, g_room[NG] = {}, g_lead[NG] = {};
    int g_n[NG] = {};
    const uint32_t ref = T(0, 0);
    const char *t = name.c_str();
    for (int c = 0; c < K24_CLUSTERS; c++) {
        const int b = 2 * c, n = plan.c[c].n, S = k24_item(plan.c[c].item[n - 1]).e;
        for (int r = 0; r < 2; r++) {
            span.push_back(d(T(b + r, 2), T(b + r, 0)));
            entry.push_back(d(T(b + r, 0), ref));
            end.push_back(d(T(b + r, 2), ref));
        }
        skew.push_back(d(T(b + 1, 1), T(b, 1)));
        auto tf = [&](int s) { return T(b, 64 + 2 * s); }; // the tiles of step s are there
        auto ti = [&](int s) { return T(b, 65 + 2 * s); }; // the products of step s are issued
        head.push_back(d(tf(0), T(b, 0)));
        stream.push_back(d(ti(S - 1), tf(0)));
        tail.push_back(d(T(b, 2), ti(S - 1)));
        for (int s = 1; s < S; s++) {
            int g = std::min(NG - 1, s / G);
            double st = d(tf(s), tf(s - 1));
            steps.push_back(st);
            g_step[g] += st;
            g_issue[g] += d(ti(s - 1), tf(s - 1));
            g_wait[g] += d(tf(s), ti(s - 1));
            g_room[g] += (double)T(b, 576 + 2 * s);
            g_lead[g] += d(tf(s), T(b, 577 + 2 * s));
            g_n[g]++;
        }
        for (int i = 0; i < n; i++) {
            int e = k24_item(plan.c[c].item[i]).e;
            wo[i][0].push_back(d(T(b, 8 + 4 * i), ti(e - 1)));
            for (int q = 1; q < 4; q++) wo[i][q].push_back(d(T(b, 8 + 4 * i + q), T(b, 7 + 4 * i + q)));
        }
        endwait.push_back(d(T(b, 32), T(b, 10 + 4 * (n - 1))));
        endsync.push_back(d(T(b, 2), T(b, 32)));
    }
    printf("trace %s: %.3f us per launch at %.0f MHz is %.0f cycles\n", t, us, mhz, us * mhz);
    {
        // the timer counts nanoseconds and is the same on every SM
        std::vector<double> gap, rate, first, last;
        uint32_t e0 = T(0, 4);
        for (int b = 1; b < 148; b++)
            if ((int32_t)(T(b, 4) - e0) < 0) e0 = T(b, 4);
        for (int b = 0; b < 148; b++) {
            gap.push_back(d(T(b, 4), T(b, 6)));
            rate.push_back(1000.0 * d(T(b, 2), T(b, 0)) / std::max(1.0, d(T(b, 5), T(b, 4))));
            first.push_back(d(T(b, 4), e0));
            last.push_back(d(T(b, 5), e0));
        }
        printf("trace %s: by the timer, ns: a block is idle between two launches for %.0f (min %.0f, max %.0f). Blocks start within %.0f, "
               "end within %.0f, first start to last end %.0f. The cycle counter runs at %.0f MHz\n",
               t, med(gap), mn(gap), mx(gap), mx(first), mx(last) - mn(last), mx(last), med(rate));
        printf("trace %s: start of each cluster after the first start, ns:", t);
        for (int c = 0; c < K24_CLUSTERS; c++) printf(" %.0f", first[2 * c]);
        printf("\ntrace %s: end of each cluster after the first start, ns:", t);
        for (int c = 0; c < K24_CLUSTERS; c++) printf(" %.0f", std::max(last[2 * c], last[2 * c + 1]));
        printf("\n");
    }
    printf("trace %s: a block from entry to end: median %.0f, min %.0f, max %.0f. Entries lie within %.0f cycles, ends within %.0f, "
           "first entry to last end %.0f\n",
           t, med(span), mn(span), mx(span), mx(entry) - mn(entry), mx(end) - mn(end), mx(end) - mn(entry));
    printf("trace %s: block 1 leaves the cluster barrier this long after block 0: median %.0f, min %.0f, max %.0f\n", t, med(skew), mn(skew),
           mx(skew));
    printf("trace %s: a cluster: entry to first step %.0f (max %.0f), first step to last products issued %.0f (max %.0f), then to "
           "the end %.0f (max %.0f)\n",
           t, med(head), mx(head), med(stream), mx(stream), med(tail), mx(tail));
    {
        std::vector<double> a, b2, c2;
        for (int c = 0; c < K24_CLUSTERS; c++) {
            a.push_back(d(T(2 * c, 1), T(2 * c, 0)));
            b2.push_back(d(T(2 * c, 3), T(2 * c, 1)));
            c2.push_back(d(T(2 * c, 64), T(2 * c, 3)));
        }
        printf("trace %s: the start: entry to the cluster barrier passed %.0f, then to the first look of the product thread %.0f, then "
               "to the first tiles there %.0f (medians)\n",
               t, med(a), med(b2), med(c2));
    }
    double sum = 0;
    for (double v : steps) sum += v;
    printf("trace %s: a step: mean %.1f, p10 %.0f, p50 %.0f, p90 %.0f, p99 %.0f, max %.0f\n", t, sum / steps.size(), pct(steps, 0.1),
           pct(steps, 0.5), pct(steps, 0.9), pct(steps, 0.99), mx(steps));
    const char *rows[] = {"step ", "issue", "wait ", "room ", "lead "};
    double *vals[] = {g_step, g_issue, g_wait, g_room, g_lead};
    printf("trace %s: means over groups of 8 steps. step: from tiles there to the next tiles there. issue: tiles there to products "
           "issued. wait: products issued to the next tiles there. room: the copy thread waits for a free unit. lead: copies issued "
           "to tiles used\n",
           t);
    for (int r = 0; r < 5; r++) {
        printf("trace %s: %s", t, rows[r]);
        for (int g = 0; g < NG; g++)
            if (g_n[g]) printf(" %4.0f", vals[r][g] / g_n[g]);
        printf("\n");
    }
    for (int i = 0; i < K24_MAXI; i++)
        if (!wo[i][0].empty())
            printf("trace %s: write-out of item %d (%zu clusters): starts %.0f after its last products were issued, flag %.0f, boxes "
                   "%.0f, stores done %.0f (medians; max of the first %.0f)\n",
                   t, i, wo[i][0].size(), med(wo[i][0]), med(wo[i][1]), med(wo[i][2]), med(wo[i][3]), mx(wo[i][0]));
    printf("trace %s: end: the last stores are read after %.0f (max %.0f), then to the end %.0f (max %.0f)\n", t, med(endwait),
           mx(endwait), med(endsync), mx(endsync));
    for (int c : {10, 11}) {
        const int b = 2 * c, n = plan.c[c].n, S = k24_item(plan.c[c].item[n - 1]).e;
        // the write-outs of the cluster on its own clock: every time is cycles after the entry of block 0
        for (int i = 0; i < n; i++) {
            const It24 it = k24_item(plan.c[c].item[i]);
            printf("trace %s: cluster %d item %d (tile %d, steps %d..%d, mode %d): last products issued at %.0f.", t, c, i, it.tile, it.s0,
                   it.e, it.mode, d(T(b, 65 + 2 * (it.e - 1)), T(b, 0)));
            for (int r = 0; r < 2; r++)
                for (int w : {0, 7}) {
                    const int base = (w == 7 ? 36 : 8) + 4 * i;
                    printf(" Block %d warp %d: sums seen %.0f, flag passed %.0f, boxes sent %.0f, done %.0f.", r, w,
                           d(T(b + r, base), T(b + r, 0)), d(T(b + r, base + 1), T(b + r, 0)), d(T(b + r, base + 2), T(b + r, 0)),
                           d(T(b + r, base + 3), T(b + r, 0)));
                }
            printf("\n");
        }
        printf("trace %s: cluster %d, cycles of each step:", t, c);
        for (int s = 1; s < S; s++) printf(" %.0f", d(T(b, 64 + 2 * s), T(b, 62 + 2 * s)));
        printf("\n");
    }
}

// Prints what the light trace of the last launch of a method says: for every kind of cluster (the same list of items)
// where its time goes. Cycles are those of the SM's counter, and nanoseconds are those of the timer all SMs share
static void report_light(const std::string &name, const uint32_t *dev, const Plan24 &plan, double us, double mhz) {
    std::vector<uint32_t> h((size_t)148 * K24_TRACE);
    CUDA_CHECK(cudaMemcpy(h.data(), dev, h.size() * 4, cudaMemcpyDeviceToHost));
    auto T = [&](int b, int i) { return h[(size_t)b * K24_TRACE + i]; };
    auto d = [](uint32_t a, uint32_t b) { return (double)(int32_t)(a - b); };
    auto med = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v.empty() ? 0.0 : v[v.size() / 2];
    };
    auto mx = [](const std::vector<double> &v) { return v.empty() ? 0.0 : *std::max_element(v.begin(), v.end()); };
    auto mn = [](const std::vector<double> &v) { return v.empty() ? 0.0 : *std::min_element(v.begin(), v.end()); };
    const char *t = name.c_str();
    const double per_product = 128.4; // cycles of the tensor cores for one product
    uint32_t e0 = T(0, 4);
    for (int b = 1; b < 148; b++)
        if ((int32_t)(T(b, 4) - e0) < 0) e0 = T(b, 4);
    std::vector<double> gap, rate, first, last, end_ns(K24_CLUSTERS);
    for (int b = 0; b < 148; b++) {
        gap.push_back(d(T(b, 4), T(b, 6)));
        rate.push_back(1000.0 * d(T(b, 2), T(b, 0)) / std::max(1.0, d(T(b, 5), T(b, 4))));
        first.push_back(d(T(b, 4), e0));
        last.push_back(d(T(b, 5), e0));
    }
    for (int c = 0; c < K24_CLUSTERS; c++) end_ns[c] = std::max(last[2 * c], last[2 * c + 1]);
    printf("light %s: %.3f us per launch at %.0f MHz is %.0f cycles. By the timer, ns: a block is idle between two launches for %.0f "
           "(min %.0f), blocks start within %.0f, first start to last end %.0f, ends lie within %.0f. The cycle counter runs at %.0f MHz\n",
           t, us, mhz, us * mhz, med(gap), mn(gap), mx(first), mx(last), mx(last) - mn(last), med(rate));
    {
        std::vector<int> order(K24_CLUSTERS);
        for (int c = 0; c < K24_CLUSTERS; c++) order[c] = c;
        std::sort(order.begin(), order.end(), [&](int a, int b) { return end_ns[a] > end_ns[b]; });
        printf("light %s: the clusters that end last, ns after the first start:", t);
        for (int i = 0; i < 8; i++) printf(" %d at %.0f,", order[i], end_ns[order[i]]);
        printf(" and the median cluster at %.0f\n", med(end_ns));
    }
    // kinds of clusters: the same items in steps and modes
    std::vector<std::string> keys;
    std::vector<std::vector<int>> members;
    for (int c = 0; c < K24_CLUSTERS; c++) {
        std::string key;
        for (uint32_t i = 0; i < plan.c[c].n; i++) {
            const It24 it = k24_item(plan.c[c].item[i]);
            char buf[64];
            snprintf(buf, sizeof buf, "%s%d..%d%s", i ? " " : "", it.s0, it.e, it.mode == 1 ? "s" : it.mode == 2 ? "a" : "");
            key += buf;
        }
        size_t k = 0;
        while (k < keys.size() && keys[k] != key) k++;
        if (k == keys.size()) {
            keys.push_back(key);
            members.push_back({});
        }
        members[k].push_back(c);
    }
    for (size_t k = 0; k < keys.size(); k++) {
        const std::vector<int> &m = members[k];
        const int c0 = m[0], n = plan.c[c0].n;
        std::vector<It24> it;
        for (int i = 0; i < n; i++) it.push_back(k24_item(plan.c[c0].item[i]));
        const int S = it[n - 1].e;
        // products issued before the end of step s, at 4 for every item in a step
        auto products = [&](int s_end) {
            double q = 0;
            for (int i = 0; i < n; i++) q += 4.0 * std::max(0, std::min(s_end, it[i].e) - it[i].s0);
            return q;
        };
        std::vector<double> ends, bar, look, tiles, stream, tail, total;
        for (int c : m) {
            const int b = 2 * c;
            ends.push_back(end_ns[c]);
            bar.push_back(d(T(b, 1), T(b, 0)));
            look.push_back(d(T(b, 3), T(b, 0)));
            tiles.push_back(d(T(b, 7), T(b, 0)));
            stream.push_back(d(T(b, K24_TRACE_ITEM + 2 * (n - 1) + 1), T(b, 7)));
            tail.push_back(d(T(b, 2), T(b, K24_TRACE_ITEM + 2 * (n - 1) + 1)));
            total.push_back(d(T(b, 2), T(b, 0)));
        }
        printf("light %s: kind [%s], %zu clusters from %d: ends at %.0f ns (max %.0f). Cycles: entry to end %.0f = start %.0f (cluster "
               "barrier at %.0f, product thread at %.0f) + stream %.0f (%.0f at the pace of the tensor cores for %d steps) + tail %.0f\n",
               t, keys[k].c_str(), m.size(), c0, med(ends), mx(ends), med(total), med(tiles), med(bar), med(look), med(stream),
               products(S) * per_product, S, med(tail));
        for (int i = 0; i < n; i++) {
            std::vector<double> issued, wait, seen, flag, boxes, done;
            for (int c : m) {
                const int b = 2 * c;
                const uint32_t li = T(b, K24_TRACE_ITEM + 2 * i + 1);
                issued.push_back(d(li, T(b, 7)));
                wait.push_back(i >= 2 ? (double)T(b, K24_TRACE_ITEM + 2 * i) : 0.0);
                // the four warps with readings: the first to see the sums, the last to pass each later point
                double a_seen = 1e18, a_flag = -1e18, a_boxes = -1e18, a_done = -1e18;
                const double ref = d(li, T(b, 0)); // on the clock of block 0, after its entry
                for (int r = 0; r < 2; r++)
                    for (int base : {8, 36}) {
                        auto at = [&](int q) { return d(T(b + r, base + 4 * i + q), T(b + r, 0)) - ref; };
                        a_seen = std::min(a_seen, at(0));
                        a_flag = std::max(a_flag, at(1));
                        a_boxes = std::max(a_boxes, at(2));
                        a_done = std::max(a_done, at(3));
                    }
                seen.push_back(a_seen);
                flag.push_back(a_flag);
                boxes.push_back(a_boxes);
                done.push_back(a_done);
            }
            printf("light %s:   item %d (steps %d..%d): last products issued %.0f after the first tiles, %.0f behind the tensor pace; the "
                   "thread waited %.0f for its set (max %.0f). After that issue: sums seen %.0f, flag passed %.0f, boxes sent %.0f, "
                   "done %.0f (max %.0f)\n",
                   t, i, it[i].s0, it[i].e, med(issued), med(issued) - products(it[i].e) * per_product, med(wait), mx(wait), med(seen),
                   med(flag), med(boxes), med(done), mx(done));
        }
        std::vector<double> rd, sync;
        for (int c : m) {
            const int b = 2 * c;
            rd.push_back(std::max(d(T(b, 32), T(b, 0)), d(T(b, 33), T(b, 0))) - d(T(b, K24_TRACE_ITEM + 2 * (n - 1) + 1), T(b, 0)));
            sync.push_back(d(T(b, 2), T(b, 0)) - std::max(d(T(b, 32), T(b, 0)), d(T(b, 33), T(b, 0))));
        }
        printf("light %s:   the end: the last stores are read %.0f after the last issue, and the block ends %.0f later\n", t, med(rd),
               med(sync));
    }
}

struct Method {
    std::string name;
    std::function<void(Set &)> launch;
    bool bitwise = false; // compare its bits with kernel 22
    bool exact = false;   // and they must be the same: the same tiles are cut along k, and k runs in the same order
    bool ours = true;
    bool nocheck = false;      // it leaves C unfinished (a switch of the build with switches)
    uint32_t *trace = nullptr; // its trace on the device
    bool light = false;        // the trace is the light one
    std::shared_ptr<Plan24> plan;
};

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

int main(int argc, char **argv) {
    bool prof = argc > 1 && std::string(argv[1]) == "prof"; // bench prof <methods> [rounds]: for a profiler
    bool loop = (argc > 1 && std::string(argv[1]) == "loop") || prof;
    bool probe_mma = argc > 1 && std::string(argv[1]) == "mma";
    bool probe_hold = argc > 1 && std::string(argv[1]) == "hold";
    bool probe_parts = argc > 1 && std::string(argv[1]) == "parts";
    bool probe_pace = argc > 1 && std::string(argv[1]) == "pace";
    int rounds = !loop && argc > 1 ? atoi(argv[1]) : 7, n = !loop && argc > 2 ? atoi(argv[2]) : 1000;
    int mode = !loop && argc > 3 ? atoi(argv[3]) : 0;
    std::string spec = loop ? (argc > 2 ? argv[2] : "k23") : argc > 4 ? argv[4] : "blas,k22,k23,e61:rr:st350:pc700";
    double long_sec = !loop && argc > 5 ? atof(argv[5]) : 0;
    int loop_count = loop && argc > 3 ? atoi(argv[3]) : prof ? 2 : 400;
    int sms;
    CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    if (sms != 148 || n <= 0 || rounds < 0 || mode < 0 || mode > 3) {
        fprintf(stderr, "B200 only. See the top of bench.cu for the arguments\n");
        return 1;
    }
    {
        // K24_L2P=<MB>: the part of L2 that is set aside for lines that are marked to stay (evict_last)
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        size_t have = 0;
        CUDA_CHECK(cudaDeviceGetLimit(&have, cudaLimitPersistingL2CacheSize));
        printf("L2: %d bytes, at most %d bytes for lines that stay, %zu set aside now\n", prop.l2CacheSize, prop.persistingL2CacheMaxSize, have);
        if (const char *e = getenv("K24_L2P")) {
            size_t want = (size_t)(atof(e) * 1048576.0);
            if (want > (size_t)prop.persistingL2CacheMaxSize) want = (size_t)prop.persistingL2CacheMaxSize;
            CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, want));
            CUDA_CHECK(cudaDeviceGetLimit(&have, cudaLimitPersistingL2CacheSize));
            printf("L2: %zu bytes set aside after K24_L2P=%s\n", have, e);
        }
    }
    CUDA_CHECK(cudaFuncSetAttribute(who, cudaFuncAttributeMaxDynamicSharedMemorySize, PROBE_SMEM));
    CUDA_CHECK(cudaFuncSetAttribute(lat, cudaFuncAttributeMaxDynamicSharedMemorySize, PROBE_SMEM));
    CUDA_CHECK(cudaFuncSetAttribute(bf16gemm_22, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES));
    CUDA_CHECK(cudaFuncSetAttribute(bf16gemm_23, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES));
    CUDA_CHECK(cudaFuncSetAttribute(bf16gemm_23t, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES));
    CUDA_CHECK(cudaFuncSetAttribute((bf16gemm_24<12, 1, 0>), cudaFuncAttributeMaxDynamicSharedMemorySize, (k24_smem_bytes<12>())));
    CUDA_CHECK(cudaFuncSetAttribute((bf16gemm_24<12, 2, 0>), cudaFuncAttributeMaxDynamicSharedMemorySize, (k24_smem_bytes<12>())));
    CUDA_CHECK(cudaFuncSetAttribute((bf16gemm_24<12, 2, 0, 1>), cudaFuncAttributeMaxDynamicSharedMemorySize, (k24_smem_bytes<12>())));
    CUDA_CHECK(cudaFuncSetAttribute((bf16gemm_24<12, 1, 1>), cudaFuncAttributeMaxDynamicSharedMemorySize, (k24_smem_bytes<12>())));
    CUDA_CHECK(cudaFuncSetAttribute((bf16gemm_24<12, 2, 1>), cudaFuncAttributeMaxDynamicSharedMemorySize, (k24_smem_bytes<12>())));
    CUDA_CHECK(cudaFuncSetAttribute((bf16gemm_24<12, 1, 2>), cudaFuncAttributeMaxDynamicSharedMemorySize, (k24_smem_bytes<12>())));
    CUDA_CHECK(cudaFuncSetAttribute((bf16gemm_24<12, 2, 2>), cudaFuncAttributeMaxDynamicSharedMemorySize, (k24_smem_bytes<12>())));
    nvmlInit();
    nvmlDevice_t nvdev;
    nvmlDeviceGetHandleByIndex(0, &nvdev);
    auto sm_clock = [&]() {
        unsigned int clk = 0;
        nvmlDeviceGetClockInfo(nvdev, NVML_CLOCK_SM, &clk);
        return (double)clk;
    };

    if (probe_pace) {
        auto out = alloc<uint32_t>(148 * 4);
        std::vector<uint32_t> o(148 * 4);
        struct Work {
            const char *name;
            int products;
            std::function<void(int, int, int)> launch;
        };
        const int S = RATE_SMEM;
#define PACE(M, P) \
    CUDA_CHECK(cudaFuncSetAttribute((step_cost<M, P>), cudaFuncAttributeMaxDynamicSharedMemorySize, S)); \
    works.push_back({#M "/" #P, P, [=](int n, int others, int how) { step_cost<M, P><<<148, K24_NT, S>>>(out, n, others, how); }});
        std::vector<Work> works;
        PACE(3, 1) PACE(2, 1) PACE(0, 1) PACE(6, 1) PACE(7, 1) PACE(8, 1) PACE(9, 1) PACE(10, 1)
        PACE(3, 2) PACE(2, 2) PACE(0, 2) PACE(6, 2) PACE(7, 2) PACE(8, 2) PACE(9, 2) PACE(10, 2)
        PACE(0, 4) PACE(6, 4) PACE(7, 4) PACE(8, 4) PACE(9, 4) PACE(10, 4)
        printf("pace: cycles per round of the issuing thread (and until all products are done), medians of 74 clusters\n");
        const int n = 256;
        for (auto &w : works) {
            for (int r = 0; r < 2; r++) w.launch(n, 0, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(o.data(), out, o.size() * 4, cudaMemcpyDeviceToHost));
            std::vector<double> a, b;
            for (int c = 0; c < 74; c++) {
                a.push_back(o[c * 4] / (double)n);
                b.push_back(o[c * 4 + 1] / (double)n);
            }
            std::sort(a.begin(), a.end());
            std::sort(b.begin(), b.end());
            printf("pace: mode/P %-6s %7.1f (%7.1f)\n", w.name, a[37], b[37]);
            fflush(stdout);
        }
        return 0;
    }

    if (probe_parts) {
        auto med_of = [](std::vector<double> v) {
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        auto out = alloc<uint32_t>(148 * 16);
        std::vector<uint32_t> o(148 * 16);
        auto fetch = [&]() {
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(o.data(), out, o.size() * 4, cudaMemcpyDeviceToHost));
        };
        // ---- looks at a barrier
        {
            const char *what[] = {"mbar_wait", "one try_wait", "one test_wait", "a load of its 64 bits", "nothing", "mbar_wait_sleep"};
            const int n = 256;
            double none = 0;
            for (int mode : {4, 0, 1, 2, 3, 5}) {
                CUDA_CHECK(cudaMemset(out, 0, 148 * 16 * 4));
                for (int r = 0; r < 3; r++) {
                    if (mode == 0) wait_cost<0><<<148, NT>>>(out, n);
                    if (mode == 1) wait_cost<1><<<148, NT>>>(out, n);
                    if (mode == 2) wait_cost<2><<<148, NT>>>(out, n);
                    if (mode == 3) wait_cost<3><<<148, NT>>>(out, n);
                    if (mode == 4) wait_cost<4><<<148, NT>>>(out, n);
                    if (mode == 5) wait_cost<5><<<148, NT>>>(out, n);
                }
                fetch();
                std::vector<double> v;
                for (int b = 0; b < 148; b++) v.push_back(o[b * 16] / (double)n);
                double m = med_of(v);
                if (mode == 4) none = m;
                printf("parts barrier: %-22s %7.1f cycles per look, %7.1f more than nothing (sum %u)\n", what[mode], m, m - none, o[1]);
                if (mode == 4) {
                    const char *st[] = {"count 2 after init", "after 1 arrival", "after 2 arrivals", "after 3 arrivals", "after an arrival that expects 100 bytes"};
                    for (int i = 0; i < 5; i++) printf("parts barrier: bits %-40s %08x %08x\n", st[i], o[3 + 2 * i], o[2 + 2 * i]);
                }
            }
        }
        // ---- reads of tensor memory
        {
            CUDA_CHECK(cudaFuncSetAttribute(tmem_read<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, 4096));
            const char *what[] = {"4 warps, 8 loads of 32 columns", "4 warps, 4 loads of 64 columns", "4 warps, 2 loads of 128 columns",
                                  "8 warps, 1 load of 128 columns", "8 warps, 4 loads of 32 columns"};
            const int reps = 16;
            for (int mode = 0; mode < 5; mode++) {
                CUDA_CHECK(cudaMemset(out, 0, 148 * 16 * 4));
                for (int r = 0; r < 2; r++) {
                    if (mode == 0) tmem_read<0><<<148, 320>>>(out, reps);
                    if (mode == 1) tmem_read<1><<<148, 320>>>(out, reps);
                    if (mode == 2) tmem_read<2><<<148, 320>>>(out, reps);
                    if (mode == 3) tmem_read<3><<<148, 320>>>(out, reps);
                    if (mode == 4) tmem_read<4><<<148, 320>>>(out, reps);
                }
                fetch();
                std::vector<double> slow, fast;
                for (int b = 0; b < 148; b++) {
                    double hi = 0, lo = 1e30;
                    for (int w = 0; w < (mode >= 3 ? 8 : 4); w++) {
                        hi = std::max(hi, o[b * 16 + w] / (double)reps);
                        lo = std::min(lo, o[b * 16 + w] / (double)reps);
                    }
                    slow.push_back(hi);
                    fast.push_back(lo);
                }
                printf("parts tensor memory: %-34s a set is read in %7.1f cycles (slowest warp; fastest warp %7.1f), medians of 148 blocks\n",
                       what[mode], med_of(slow), med_of(fast));
            }
        }
        // ---- the rate of the tensor cores
        {
            CUDA_CHECK(cudaFuncSetAttribute(mma_rate<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, RATE_SMEM));
            CUDA_CHECK(cudaFuncSetAttribute(mma_rate<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, RATE_SMEM));
            CUDA_CHECK(cudaFuncSetAttribute(mma_rate<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, RATE_SMEM));
            CUDA_CHECK(cudaFuncSetAttribute(mma_rate<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, RATE_SMEM));
            const char *what[] = {"one set", "two sets, 4 + 4", "two sets, a slice of A twice in a row", "the same with the collector"};
            auto launch = [&](int mode, int blocks, int rounds, int random) {
                if (mode == 0) mma_rate<0><<<blocks, NT, RATE_SMEM>>>(out, rounds, random);
                if (mode == 1) mma_rate<1><<<blocks, NT, RATE_SMEM>>>(out, rounds, random);
                if (mode == 2) mma_rate<2><<<blocks, NT, RATE_SMEM>>>(out, rounds, random);
                if (mode == 3) mma_rate<3><<<blocks, NT, RATE_SMEM>>>(out, rounds, random);
            };
            for (int random = 0; random < 2; random++)
                for (int mode = 0; mode < 4; mode++) {
                    const int rounds = 64;
                    for (int r = 0; r < 3; r++) launch(mode, 148, rounds, random);
                    fetch();
                    std::vector<double> issued, done;
                    for (int c = 0; c < 74; c++) {
                        issued.push_back(o[c * 4] / (16.0 * rounds));
                        done.push_back(o[c * 4 + 1] / (16.0 * rounds));
                    }
                    printf("parts rate: %-40s %s  issued in %6.1f cycles per product, done in %6.1f (min %6.1f, max %6.1f), clock %4.0f MHz\n",
                           what[mode], random ? "random" : "zeros ", med_of(issued), med_of(done), *std::min_element(done.begin(), done.end()),
                           *std::max_element(done.begin(), done.end()), sm_clock());
                }
            // energy of a product: half of the SMs run, so that the power stays below the cap
            auto energy = [&]() {
                unsigned long long e = 0;
                nvmlDeviceGetTotalEnergyConsumption(nvdev, &e);
                return (double)e;
            };
            auto now = []() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
            const int rounds = 2048, blocks = 74;
            for (int pass = 0; pass < 2; pass++)
                for (int cfg = 0; cfg < 6; cfg++) {
                    const int mode = cfg < 4 ? cfg : cfg - 4, random = cfg < 4;
                    double w = 0, us = 0, cyc = 0;
                    for (int rep = 0; rep < 2; rep++) {
                        const double sec = rep ? 1.6 : 0.3, t0 = now(), e0 = energy();
                        long count = 0;
                        while (now() - t0 < sec) {
                            for (int i = 0; i < 8; i++) launch(mode, blocks, rounds, random);
                            CUDA_CHECK(cudaDeviceSynchronize());
                            count += 8;
                        }
                        const double dt = now() - t0;
                        w = (energy() - e0) / 1000 / dt;
                        us = dt * 1e6 / count;
                    }
                    fetch();
                    std::vector<double> done;
                    for (int c = 0; c < blocks / 2; c++) done.push_back(o[c * 4 + 1] / (16.0 * rounds));
                    cyc = med_of(done);
                    const double products = 16.0 * rounds * (blocks / 2);
                    printf("parts energy %d: %-40s %s  %7.1f W, %8.1f us per launch, %6.1f cycles per product, clock %4.0f MHz, "
                           "%6.3f uJ per product above 242 W\n",
                           pass, what[mode], random ? "random" : "zeros ", w, us, cyc, sm_clock(), (w - 242) * us / products);
                    fflush(stdout);
                }
        }
        return 0;
    }

    if (probe_hold) {
        auto energy = [&]() {
            unsigned long long e = 0;
            nvmlDeviceGetTotalEnergyConsumption(nvdev, &e);
            return (double)e; // mJ
        };
        auto watts = [&]() {
            unsigned int p = 0;
            nvmlDeviceGetPowerUsage(nvdev, &p);
            return p / 1000.0;
        };
        auto now = []() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
        // 0.5 s to settle, then 1.5 s measured. launch = nullptr: nothing runs
        auto measure = [&](const char *name, const std::function<void()> &launch) {
            for (int rep = 0; rep < 2; rep++) {
                const double sec = rep ? 1.5 : 0.5, t0 = now(), e0 = energy();
                long count = 0;
                while (now() - t0 < sec) {
                    if (launch) {
                        for (int i = 0; i < 200; i++) launch();
                        CUDA_CHECK(cudaDeviceSynchronize());
                        count += 200;
                    } else
                        usleep(20000);
                }
                const double dt = now() - t0, e1 = energy();
                if (rep)
                    printf("hold %-58s %7.1f W by the energy counter, %7.1f W last reading, clock %4.0f MHz, %7.2f us per launch\n", name,
                           (e1 - e0) / 1000 / dt, watts(), sm_clock(), count ? dt * 1e6 / count : 0.0);
                fflush(stdout);
            }
        };
        const uint32_t ns = 100000;
        measure("nothing runs", nullptr);
        measure("launches that return at once", [&]() { hold<<<148, NT>>>(0, 0, 0, 0); });
        measure("all threads at the block barrier", [&]() { hold<<<148, NT>>>(0, ns, 0, 0); });
        measure("1 warp spins", [&]() { hold<<<148, NT>>>(0, ns, 1, 0); });
        measure("4 warps spin", [&]() { hold<<<148, NT>>>(0, ns, 4, 0); });
        measure("5 warps spin", [&]() { hold<<<148, NT>>>(0, ns, 5, 0); });
        measure("4 warps wait with a time hint", [&]() { hold<<<148, NT>>>(1, ns, 4, 0); });
        measure("4 warps look between sleeps of 2 us", [&]() { hold<<<148, NT>>>(2, ns, 4, 0); });
        measure("all threads at the block barrier, with tensor memory", [&]() { hold<<<148, NT>>>(0, ns, 0, 1); });
        measure("4 warps spin, with tensor memory", [&]() { hold<<<148, NT>>>(0, ns, 4, 1); });
        measure("nothing runs", nullptr);
        return 0;
    }

    if (probe_mma) {
        CUDA_CHECK(cudaFuncSetAttribute(mma_probe, cudaFuncAttributeMaxDynamicSharedMemorySize, MMA_PROBE_SMEM));
        auto out = alloc<uint32_t>(K24_CLUSTERS * 600);
        std::vector<uint32_t> o(K24_CLUSTERS * 600);
        const int count = 256;
        printf("mma: %d rounds on all 74 clusters, medians over the clusters, in cycles per round\n", count);
        const char *what[] = {"1 product", "4 products + commit", "wait on a complete barrier", "4 products + commit + wait", "clock read",
                              "nothing"};
        auto run = [&](int mode, int gap, int stamps) {
            for (int r = 0; r < 3; r++) mma_probe<<<148, NT, MMA_PROBE_SMEM>>>(out, count, gap, stamps, mode);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(o.data(), out, o.size() * 4, cudaMemcpyDeviceToHost));
            std::vector<double> total, issued;
            for (int c = 0; c < K24_CLUSTERS; c++) {
                total.push_back(o[c * 600] / (double)count);
                issued.push_back(o[c * 600 + 1] / (double)count);
            }
            std::sort(total.begin(), total.end());
            std::sort(issued.begin(), issued.end());
            printf("mma mode %d (%s) gap %3d stamps %d: loop %.1f (min %.1f, max %.1f), until all products are done %.1f, clock %.0f MHz\n", mode,
                   what[mode], gap, stamps, issued[37], issued[0], issued[73], total[37], sm_clock());
            if (stamps) {
                printf("mma mode %d gap %3d: cycles between rounds 0 to 31 of cluster 10:", mode, gap);
                for (int i = 1; i < 32; i++) printf(" %u", o[10 * 600 + 8 + i] - o[10 * 600 + 7 + i]);
                printf("\n");
            }
            fflush(stdout);
        };
        for (int gap : {0, 1, 2, 4, 8, 16, 32, 64}) run(5, gap, 0);
        run(4, 0, 0);
        run(2, 0, 0);
        for (int gap : {0, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128}) run(0, gap, 0);
        run(0, 0, 1);
        run(0, 16, 1);
        run(1, 0, 0);
        run(1, 0, 1);
        run(3, 0, 0);
        run(3, 0, 1);
        for (int gap : {8, 16, 32, 64}) run(3, gap, 0);
        return 0;
    }

    // the layout: SM of each block and the two groups of clusters
    std::vector<uint32_t> smid = probe_smid();
    std::vector<int> grp = probe_groups();
    std::vector<int> g0, g1, all;
    int odd_pairs = 0;
    for (int c = 0; c < K24_CLUSTERS; c++) {
        all.push_back(c);
        (grp[2 * c] == 0 ? g0 : g1).push_back(c);
        odd_pairs += grp[2 * c] != grp[2 * c + 1];
    }
    printf("layout: block 0 on SM %u, block 6 on SM %u, groups of %zu and %zu clusters, clusters across groups %d\n", smid[0], smid[6],
           g0.size(), g1.size(), odd_pairs);
    printf("layout: group of each cluster: ");
    for (int c = 0; c < K24_CLUSTERS; c++) printf("%d", grp[2 * c]);
    printf("\n");
    // the control: lists of the same sizes that mix the groups
    std::vector<int> x0, x1;
    for (int c = 0; c < K24_CLUSTERS; c++) (c % 2 == 0 && x0.size() < g0.size() ? x0 : x1).push_back(c);

    Set data;
    auto flags = alloc<unsigned>(640);
    auto flags24 = alloc<unsigned>(K24_FLAGS);
    CUDA_CHECK(cudaMemset(flags, 0, 640 * 4));
    CUDA_CHECK(cudaMemset(flags24, 0, K24_FLAGS * 4));
    Sched sc{34, 222, 3, 0, 16, 1.f / 16, 0};

    // bench loop does not start cuBLAS, so that Compute Sanitizer sees only our kernel (the start-up of cuBLAS
    // counts as an error in its memory check)
    const bool with_blas = !loop || prof;
    cublasHandle_t h = nullptr;
    cublasLtHandle_t lt = nullptr;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t ab = nullptr, cl = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    uint64_t ws_bytes = 64ull << 20;
    unsigned char *ws = nullptr;
    if (with_blas) {
        CUBLAS_CHECK(cublasCreate(&h));
        CUBLAS_CHECK(cublasLtCreate(&lt));
        CUBLAS_CHECK(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&ab, CUDA_R_16BF, D, D, D));
        CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&cl, CUDA_R_32F, D, D, D));
        CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
        ws = alloc<unsigned char>(ws_bytes);
        CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));
    }
    cublasLtMatmulHeuristicResult_t cand[8];
    int found = 0, pick = -1;

    // ---- the methods
    std::vector<Method> methods;
    bool want_lt = false;
    for (const std::string &name : split(spec, ',')) {
        Method m;
        m.name = name;
        if (!with_blas && (name == "blas" || name == "lt")) { fprintf(stderr, "bench loop does not start cuBLAS, so %s is not available\n", name.c_str()); return 1; }
        if (name == "blas") {
            m.ours = false;
            m.launch = [&, h](Set &s) {
                float a = 1, b = 0;
                CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, D, D, D, &a, s.B, CUDA_R_16BF, D, s.A, CUDA_R_16BF, D, &b, s.C,
                                          CUDA_R_32F, D, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
            };
        } else if (name == "lt") {
            m.ours = false;
            want_lt = true;
            m.launch = [&](Set &s) {
                float a = 1, b = 0;
                CUBLAS_CHECK(cublasLtMatmul(lt, op, &a, s.B, ab, s.A, ab, &b, s.C, cl, s.C, cl, &cand[pick].algo, ws, ws_bytes, 0));
            };
        } else if (name == "k22") {
            m.bitwise = m.exact = true;
            m.launch = [&](Set &s) { bf16gemm_22<<<148, NT, SMEM_BYTES>>>(s.a, s.b, s.c, D, D, D, flags, 0, sc); };
        } else if (name == "k23") {
            m.bitwise = m.exact = true;
            m.launch = [&](Set &s) { bf16gemm_23<<<148, NT, SMEM_BYTES>>>(s.a, s.b3, s.c, flags); };
        } else if (name == "k23t") {
            // kernel 23 with the light trace. The report reads it with kernel 23's plan
            auto plan = std::make_shared<Plan24>();
            memset(plan.get(), 0, sizeof(Plan24));
            std::string why;
            PlanOpt o;
            if (!k24_gen_rr(*plan, {all}, o, &why)) { fprintf(stderr, "plan of k23t failed: %s\n", why.c_str()); return 1; }
            uint32_t *trace = alloc<uint32_t>((size_t)148 * K24_TRACE);
            CUDA_CHECK(cudaMemset(trace, 0, (size_t)148 * K24_TRACE * 4));
            m.bitwise = m.exact = true;
            m.plan = plan;
            m.light = true;
            m.trace = trace;
            m.launch = [&, trace](Set &s) { bf16gemm_23t<<<148, NT, SMEM_BYTES>>>(s.a, s.b3, s.c, flags, trace); };
        } else if (name[0] == 'e') {
            std::vector<std::string> part = split(name, ':');
            if (part.size() < 2) { fprintf(stderr, "bad method %s\n", name.c_str()); return 1; }
            PlanOpt o;
            int st = 0, pc = 0, lists = 1, units = 12, dbg = -1, opt = 0, ka = 0, kb = 0;
            bool swap = false, light = false;
            for (size_t i = 2; i < part.size(); i++) {
                const std::string &t = part[i];
                if (t == "g2") lists = 2;
                else if (t == "gx") lists = 3;
                else if (t == "sw") swap = true;
                else if (t == "tr") o.transpose = true;
                else if (t == "ov") o.overlap = true;
                else if (t == "nc") o.cols = false;
                else if (t.rfind("df", 0) == 0) opt |= (t.size() > 2 ? atoi(t.c_str() + 2) & 7 : 4) << 4;
                else if (t == "bb") opt |= 8;
                else if (t == "cy") opt |= 128;
                else if (t == "el") ka = kb = 64;
                else if (t.rfind("ka", 0) == 0) ka = atoi(t.c_str() + 2);
                else if (t.rfind("kb", 0) == 0) kb = atoi(t.c_str() + 2);
                else if (t == "qs") o.q_first = false;
                else if (t.rfind("gap", 0) == 0) o.gap = atoi(t.c_str() + 3);
                else if (t.rfind("ru", 0) == 0) o.reuse = atoi(t.c_str() + 2);
                else if (t.rfind("ga", 0) == 0) o.gap_add = atoi(t.c_str() + 2);
                else if (t.rfind("st", 0) == 0) st = atoi(t.c_str() + 2);
                else if (t.rfind("pc", 0) == 0) pc = atoi(t.c_str() + 2);
                else if (t.rfind("un", 0) == 0) units = atoi(t.c_str() + 2);
                else if (t.rfind("dbg", 0) == 0) dbg = atoi(t.c_str() + 3);
                else if (t == "lt") light = true;
                else if (t.rfind("uf", 0) == 0) opt |= atoi(t.c_str() + 2) & 3;
                else { fprintf(stderr, "bad option %s in %s\n", t.c_str(), name.c_str()); return 1; }
            }
            if (ka < 0 || ka > 64 || kb < 0 || kb > 64) { fprintf(stderr, "%s: ka and kb go from 0 to 64\n", name.c_str()); return 1; }
            const int hint = ka || kb;
            opt |= ka << 8 | kb << 15;
            std::vector<std::vector<int>> ls = lists == 1 ? std::vector<std::vector<int>>{all}
                                               : lists == 2 ? std::vector<std::vector<int>>{g0, g1}
                                                            : std::vector<std::vector<int>>{x0, x1};
            if (swap && ls.size() == 2) std::swap(ls[0], ls[1]);
            auto plan = std::make_shared<Plan24>();
            memset(plan.get(), 0, sizeof(Plan24));
            std::string why;
            bool ok = part[1] == "rr" ? k24_gen_rr(*plan, ls, o, &why) : part[1] == "chunk" ? k24_gen_chunk(*plan, ls, o, &why) : false;
            PlanStats ps;
            if (!ok || !k24_check(*plan, o.overlap, &ps, &why)) {
                fprintf(stderr, "plan of %s failed: %s\n", name.c_str(), why.c_str());
                return 1;
            }
            printf("plan %s: stream steps %ld of 16384, most steps of items in a cluster %d, longest stream %d\n", name.c_str(), ps.steps,
                   ps.max_tile_steps, ps.max_steps);
            m.bitwise = !o.overlap;
            m.exact = part[1] == "rr" && lists == 1 && !o.overlap && !o.transpose;
            const std::string &e = part[0];
            const int nba = e == "e1" ? 1 : e == "e2" ? 2 : 0;
            if (!nba) { fprintf(stderr, "bad executor %s\n", e.c_str()); return 1; }
            if (o.overlap && nba != 2) { fprintf(stderr, "%s: overlap needs e2\n", name.c_str()); return 1; }
            if (hint && (nba != 2 || dbg >= 0 || light)) { fprintf(stderr, "%s: ka, kb and el need e2 without lt and dbg\n", name.c_str()); return 1; }
            if (units < 4 || units > 12 || units % 2 || (nba == 2 && units % 6)) { fprintf(stderr, "%s: bad number of units\n", name.c_str()); return 1; }
            m.nocheck = dbg > 0 && (dbg & 126);
            m.plan = plan;
            m.light = light;
            uint32_t *trace = nullptr;
            if (dbg >= 0 || light) {
                trace = alloc<uint32_t>((size_t)148 * K24_TRACE);
                CUDA_CHECK(cudaMemset(trace, 0, (size_t)148 * K24_TRACE * 4));
                if (light || (dbg & 1)) m.trace = trace;
            }
            const int ldbg = (dbg < 0 ? 0 : dbg) | 1; // the light trace with switches
            if (light && nba == 1) m.launch = [=](Set &s) { launch24<1, 2>(s, flags24, *plan, st, pc, units, trace, ldbg, opt); };
            else if (light) m.launch = [=](Set &s) { launch24<2, 2>(s, flags24, *plan, st, pc, units, trace, ldbg, opt); };
            else if (nba == 1 && dbg < 0) m.launch = [=](Set &s) { launch24<1, 0>(s, flags24, *plan, st, pc, units, nullptr, 0, opt); };
            else if (nba == 1) m.launch = [=](Set &s) { launch24<1, 1>(s, flags24, *plan, st, pc, units, trace, dbg, opt); };
            else if (dbg < 0 && hint == 1) m.launch = [=](Set &s) { launch24<2, 0, 1>(s, flags24, *plan, st, pc, units, nullptr, 0, opt); };
            else if (dbg < 0) m.launch = [=](Set &s) { launch24<2, 0>(s, flags24, *plan, st, pc, units, nullptr, 0, opt); };
            else m.launch = [=](Set &s) { launch24<2, 1>(s, flags24, *plan, st, pc, units, trace, dbg, opt); };
        } else { fprintf(stderr, "bad method %s\n", name.c_str()); return 1; }
        methods.push_back(m);
    }

    cudaEvent_t ev_a, ev_b;
    CUDA_CHECK(cudaEventCreate(&ev_a));
    CUDA_CHECK(cudaEventCreate(&ev_b));
    double host_us = 0; // host time per launch call of the last time()
    // Lines that one method marks to stay in L2 would stay for the next method too. forget() drops all marks, so
    // each method starts without the marks of the one before (K24_NORESET=1 leaves them)
    const bool no_reset = getenv("K24_NORESET") != nullptr;
    auto forget = [&]() {
        if (no_reset) return;
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaCtxResetPersistingL2Cache());
    };
    auto time = [&](const Method &m, int count) {
        CUDA_CHECK(cudaEventRecord(ev_a));
        auto h0 = std::chrono::steady_clock::now();
        for (int i = 0; i < count; i++) m.launch(data);
        host_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - h0).count() / count;
        CUDA_CHECK(cudaEventRecord(ev_b));
        CUDA_CHECK(cudaEventSynchronize(ev_b));
        float ms;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_a, ev_b));
        return 1000 * ms / count;
    };

    unsigned seed = 123456789;
    fill<<<L / 256, 256>>>(data.A, seed, mode);
    fill<<<L / 256, 256>>>(data.B, seed + L, mode);

    if (prof) {
        // one launch of each method between cudaProfilerStart and cudaProfilerStop, after 256 launches of the same method
        for (int r = 0; r < loop_count; r++)
            for (auto &m : methods) {
                if (m.name == "lt") continue;
                forget();
                for (int i = 0; i < 256; i++) m.launch(data);
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaProfilerStart());
                m.launch(data);
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaProfilerStop());
                printf("prof %d %s\n", r, m.name.c_str());
                fflush(stdout);
            }
        return 0;
    }
    if (loop) {
        if (methods[0].name == "lt") { fprintf(stderr, "loop: lt is not supported\n"); return 1; }
        CUDA_CHECK(cudaDeviceSynchronize());
        auto l0 = std::chrono::steady_clock::now();
        for (int i = 0; i < loop_count; i++) methods[0].launch(data);
        CUDA_CHECK(cudaDeviceSynchronize());
        printf("loop %s %d launches done in %.3f ms\n", methods[0].name.c_str(), loop_count,
               std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - l0).count());
        return 0;
    }

    if (want_lt) {
        CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(lt, op, ab, ab, cl, cl, pref, 8, cand, &found));
        float best = 1e9;
        int winner = -1;
        Method *ltm = nullptr;
        for (auto &m : methods) if (m.name == "lt") ltm = &m;
        for (int i = 0; i < found; i++) {
            if (cand[i].state != CUBLAS_STATUS_SUCCESS) continue;
            pick = i;
            time(*ltm, 64);
            float trials[3];
            for (float &v : trials) v = time(*ltm, 256);
            std::sort(trials, trials + 3);
            if (trials[1] < best) { best = trials[1]; winner = i; }
        }
        if (winner < 0) return 3;
        pick = winner;
        printf("Lt heuristic index %d of %d\n", pick, found);
    }

    // ---- the check: all of C against FP64, and the bits against kernel 22
    auto x = alloc<double>(), y = alloc<double>(), ref = alloc<double>();
    auto original = alloc<float>();
    auto counts = alloc<int>(3);
    widen<<<L / 256, 256>>>(data.A, x);
    widen<<<L / 256, 256>>>(data.B, y);
    double one = 1, zero = 0;
    CUBLAS_CHECK(cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, D, D, D, &one, y, D, x, D, &zero, ref, D));
    CUDA_CHECK(cudaMemset(data.C, 0xff, (size_t)L * 4));
    bf16gemm_22<<<148, NT, SMEM_BYTES>>>(data.a, data.b, data.c, D, D, D, flags, 0, sc);
    CUDA_CHECK(cudaMemcpy(original, data.C, (size_t)L * 4, cudaMemcpyDeviceToDevice));
    // launches times: C is filled with a pattern, the method runs, and all of C is checked
    auto verify = [&](const Method &m, int launches, const char *when) {
        if (m.nocheck) {
            printf("check %s %s: skipped, its switches leave C unfinished\n", when, m.name.c_str());
            return true;
        }
        int bad_launches = 0, bad = 0, bits = 0;
        float worst = 0;
        for (int i = 0; i < launches; i++) {
            CUDA_CHECK(cudaMemset(data.C, 0xff, (size_t)L * 4));
            m.launch(data);
            CUDA_CHECK(cudaMemset(counts, 0, 12));
            check<<<L / 256, 256>>>(data.C, ref, m.bitwise ? original : nullptr, counts, mode);
            int r[3];
            CUDA_CHECK(cudaMemcpy(r, counts, 12, cudaMemcpyDeviceToHost));
            float mx;
            memcpy(&mx, r + 2, 4);
            worst = std::max(worst, mx);
            bad += r[1];
            bits += r[0];
            bad_launches += r[1] || (m.exact && r[0]);
        }
        printf("check %s %s: %d launches, %d with errors, %d elements off, %d elements with other bits than k22%s, max %s error %.3g\n", when,
               m.name.c_str(), launches, bad_launches, bad, bits, !m.bitwise ? " (not compared)" : m.exact ? " (must be 0)" : " (other tiles are cut)",
               mode ? "abs" : "rel", worst);
        fflush(stdout);
        return bad_launches == 0;
    };
    bool all_ok = true;
    for (auto &m : methods) all_ok &= verify(m, 3, "before");
    if (!all_ok) { printf("FAILED the check, no timing\n"); return 2; }

    // ---- timing
    std::mt19937 rng(4096);
    std::vector<int> order(methods.size());
    for (size_t i = 0; i < order.size(); i++) order[i] = (int)i;
    for (auto &m : methods) {
        forget();
        time(m, 1536);
        printf("host: %s takes %.2f us of host time per launch call\n", m.name.c_str(), host_us);
    }
    std::vector<std::vector<double>> t(methods.size()), clk(methods.size());
    for (int j = 0; j < rounds; j++) {
        std::shuffle(order.begin(), order.end(), rng);
        for (int i : order) {
            forget();
            time(methods[i], 256);
            double us = time(methods[i], n);
            t[i].push_back(us);
            clk[i].push_back(sm_clock());
            printf("us %d %s %.4f\n", j, methods[i].name.c_str(), us);
        }
        fflush(stdout);
    }
    auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v.empty() ? 0.0 : v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
    };
    int ib = -1, i23 = -1;
    for (size_t i = 0; i < methods.size(); i++) {
        if (methods[i].name == "blas") ib = (int)i;
        if (methods[i].name == "k23") i23 = (int)i;
    }
    if (rounds) {
        printf("summary mode %d rounds %d launches %d: median us, paired median ratio to blas and to k23\n", mode, rounds, n);
        for (size_t i = 0; i < methods.size(); i++) {
            std::vector<double> rb, r23;
            for (int j = 0; j < rounds; j++) {
                if (ib >= 0) rb.push_back(t[i][j] / t[ib][j]);
                if (i23 >= 0) r23.push_back(t[i][j] / t[i23][j]);
            }
            printf("sum %-34s %8.3f  blas %.4f  k23 %.4f  min %.3f max %.3f  clock %4.0f MHz  %6.1f thousand cycles\n",
                   methods[i].name.c_str(), median(t[i]), median(rb), median(r23), *std::min_element(t[i].begin(), t[i].end()),
                   *std::max_element(t[i].begin(), t[i].end()), median(clk[i]), median(t[i]) * median(clk[i]) / 1000);
        }
        // the trace of a method is the one of its last launch, so launch it again after the others
        for (size_t i = 0; i < methods.size(); i++)
            if (methods[i].trace) {
                time(methods[i], 256);
                double us = time(methods[i], n);
                if (methods[i].light) report_light(methods[i].name, methods[i].trace, *methods[i].plan, us, sm_clock());
                else report_trace(methods[i].name, methods[i].trace, *methods[i].plan, us, sm_clock());
            }
    }

    // ---- the long pass: energy of a GEMM and the SM clock under the power cap
    if (long_sec > 0) {
        nvmlDevice_t dev = nvdev;
        for (int rep = 0; rep < 2; rep++)
            for (auto &m : methods) {
                forget();
                double est = time(m, 2000);
                int chunks = std::max(1, (int)(long_sec * 1e6 / est / 2000));
                unsigned long long e0 = 0, e1 = 0;
                std::vector<double> clocks;
                nvmlDeviceGetTotalEnergyConsumption(dev, &e0);
                double total = 0;
                for (int k = 0; k < chunks; k++) {
                    total += time(m, 2000) * 2000;
                    unsigned int clk = 0;
                    nvmlDeviceGetClockInfo(dev, NVML_CLOCK_SM, &clk);
                    clocks.push_back(clk);
                }
                nvmlDeviceGetTotalEnergyConsumption(dev, &e1);
                printf("long %d %-34s %8.3f us  %7.2f mJ per GEMM  %6.0f W  clock %4.0f MHz\n", rep, m.name.c_str(), total / (chunks * 2000.0),
                       (double)(e1 - e0) / (chunks * 2000.0), (double)(e1 - e0) / (total * 1e-3), median(clocks));
                fflush(stdout);
            }
    }

    for (auto &m : methods)
        if (m.ours) all_ok &= verify(m, 40, "after");
    std::vector<uint32_t> smid2 = probe_smid();
    printf("layout at the end: block 0 on SM %u, %s\n", smid2[0], smid2 == smid ? "same as at the start" : "CHANGED");
    printf(all_ok ? "ALL CHECKS PASSED\n" : "CHECK FAILED\n");
    CUDA_CHECK(cudaDeviceReset());
    return all_ok ? 0 : 2;
}
