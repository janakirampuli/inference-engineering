#pragma once

#include "../k26/k26.cuh"
#include "tiles.h"

namespace k27 {
using namespace k26;

__device__ __forceinline__ void read32(uint32_t at, uint32_t *v) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                 "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];\n"
                 : "=r"(v[0]), "=r"(v[1]), "=r"(v[2]), "=r"(v[3]), "=r"(v[4]), "=r"(v[5]), "=r"(v[6]), "=r"(v[7]),
                   "=r"(v[8]), "=r"(v[9]), "=r"(v[10]), "=r"(v[11]), "=r"(v[12]), "=r"(v[13]), "=r"(v[14]), "=r"(v[15]),
                   "=r"(v[16]), "=r"(v[17]), "=r"(v[18]), "=r"(v[19]), "=r"(v[20]), "=r"(v[21]), "=r"(v[22]), "=r"(v[23]),
                   "=r"(v[24]), "=r"(v[25]), "=r"(v[26]), "=r"(v[27]), "=r"(v[28]), "=r"(v[29]), "=r"(v[30]), "=r"(v[31])
                 : "r"(at));
    asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
}

template<int G>
__device__ __forceinline__ void load(uint32_t dst, const CUtensorMap *map, int x, int y, uint32_t bar) {
    if constexpr (G == 1) tma_load1(dst, map, x, y, bar);
    else asm volatile("cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes "
                      "[%0], [%1, {%2, %3}], [%4];" :: "r"(dst), "l"(map), "r"(x), "r"(y), "r"(bar) : "memory");
}

// Each worker traverses whole tiles at a fixed stride. Two sets of accumulators
// let the epilogue of tile i run concurrently with the MMA of tile i + 1.
template<int G, int W, bool NT, bool One, bool Striped, int Mix>
__global__ void __cluster_dims__(G, 1, 1) __launch_bounds__(480)
tiles(const __grid_constant__ CUtensorMap a, const __grid_constant__ CUtensorMap b,
      const __grid_constant__ CUtensorMap c, const __grid_constant__ CUtensorMap tail, Grid g) {
    static_assert(W % 16 == 0 && W <= G * 128);
    constexpr int BW = W / G, writers = W == 32 ? 4 : 8;
    constexpr int loaders = Striped ? 6 : 2;
    constexpr int stages = 6, free_stage = stages, ready = 12, consumed = 14, peer = 16, finish = 17;
    constexpr int bytes_b = (NT ? BW : (BW + 63) / 64 * 64) * 128;
    extern __shared__ uint8_t raw[];
    __shared__ uint64_t bars[18];
    __shared__ uint32_t base;
    const uint32_t origin = __cvta_generic_to_shared(raw);
    const uint32_t mem = (origin + 1023) & ~1023u;
    const uint32_t mb = __cvta_generic_to_shared(bars);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int rank = blockIdx.x % G, first = blockIdx.x / G;
    const Waves waves(g,first);
    const int count = Mix ? waves.count() : One ? 1 : 1 + (g.rows * g.cols - 1 - first) / g.workers;
    if (warp == writers && lane < 18) {
        int n = lane < stages ? (Striped ? G : 2 * G) : lane == consumed || lane == consumed + 1 ? G * writers : lane == finish ? writers : 1;
        mbar_init(mb + lane * 8, n);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if constexpr (G == 2) {
        cluster_arrive();
        cluster_wait();
    } else __syncthreads();

    int slot = 0;
    uint32_t phase = 0;
    if (warp >= writers && warp < writers + loaders) {
        const bool copy_a = warp == writers;
        const uint32_t full = G == 2 ? in_block0(mb) : mb;
        // In striped mode a warp owns one ring slot across tile boundaries.
        int next = Striped ? warp - writers : 0;
        slot = next;
        for (int t = 0; t < count; t++) {
            int tile = Mix ? waves.tile(t,Mix == 2) : first + t * g.workers;
            bool narrow = Mix && waves.narrow(t,Mix == 2);
            int bytes = (Striped || copy_a ? UNIT : 0) + (Striped || !copy_a ? (narrow ? UNIT / 2 : bytes_b) : 0);
            int row = ((One ? int(blockIdx.y) : tile / g.cols) * G + rank) * 128;
            int col = (One ? first : tile % g.cols) * W + (narrow ? (first & 1) * 128 + rank * 64 : rank * BW);
            int s = next;
            for (; s < g.steps; s += Striped ? stages : 1) {
                if (t * g.steps + s >= stages) mbar_wait(mb + (free_stage + slot) * 8, phase ^ 1);
                if (elect_one()) {
                    uint32_t barrier = full + slot * 8, dst = mem + slot * 2 * UNIT;
                    asm volatile("mbarrier.arrive.expect_tx.shared::cluster.b64 _, [%0], %1;" :: "r"(barrier), "r"(bytes) : "memory");
                    if (Striped || copy_a) load<G>(dst, &a, s * 64, row, barrier);
                    if (Striped || !copy_a) {
                        if constexpr (NT) load<G>(dst + UNIT, &b, s * 64, col, barrier);
                        else if constexpr (Mix) {
                            // The spare map holds two 64-column groups of B for a full tile.
                            if (narrow) load<2>(dst + UNIT, &b, col, s * 64, barrier);
                            else asm volatile("cp.async.bulk.tensor.3d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes "
                                              "[%0], [%1, {%2, %3, %4}], [%5];"
                                              :: "r"(dst + UNIT), "l"(&tail), "r"(0), "r"(s * 64), "r"(col / 64), "r"(barrier) : "memory");
                        } else {
                            load<G>(dst + UNIT, &b, col, s * 64, barrier);
                            if constexpr (BW > 64) load<G>(dst + UNIT + UNIT / 2, &b, col + 64, s * 64, barrier);
                        }
                    }
                }
                if constexpr (Striped) phase ^= 1;
                else if (++slot == stages) slot = 0, phase ^= 1;
            }
            if constexpr (Striped) next = s - g.steps;
        }
    } else if (warp == writers + loaders) {
        // The whole TMEM allocation starts at zero. Both CTAs must own it before the first MMA.
        uint32_t ptr = __cvta_generic_to_shared(&base);
        if constexpr (G == 2) {
            asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(ptr));
            asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
            if (rank && !lane) mbar_arrive_block0(mb + peer * 8);
            if (!rank) mbar_wait(mb + peer * 8, 0);
        } else {
            asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(ptr));
            asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
        }
        if (!rank) {
            const uint64_t da = smem_desc(mem, 16, 1024), db = smem_desc(mem + UNIT, NT ? 16 : 8192, 1024);
            for (int t = 0; t < count; t++) {
                int width = Mix && waves.narrow(t,Mix == 2) ? 128 : W;
                uint32_t desc = (1u << 4) | (1u << 7) | (1u << 10) | (!NT << 16) | ((width / 8) << 17) | ((G * 8) << 24);
                if (t >= 2) mbar_wait(mb + (consumed + (t & 1)) * 8, ((t >> 1) - 1) & 1);
                for (int s = 0; s < g.steps; s++) {
                    mbar_wait(mb + slot * 8, phase);
                    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                    if (elect_one()) {
                        uint32_t off = slot * 2048;
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            auto x = da + off + i * 2, y = db + off + i * (NT ? 2 : 128);
                            if constexpr (G == 2) umma((t & 1) * 256, x, y, desc, s | i);
                            else umma1((t & 1) * 256, x, y, desc, s | i);
                        }
                        if constexpr (G == 2) umma_commit_both(mb + (free_stage + slot) * 8);
                        else umma_commit1(mb + (free_stage + slot) * 8);
                    }
                    if (++slot == stages) slot = 0, phase ^= 1;
                }
                if (elect_one()) {
                    if constexpr (G == 2) umma_commit_both(mb + (ready + (t & 1)) * 8);
                    else umma_commit1(mb + (ready + (t & 1)) * 8);
                }
            }
        }
        __syncwarp();
        mbar_wait(mb + finish * 8, 0);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        if constexpr (G == 2) asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 0, 512;");
        else asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 0, 512;");
    } else {
        const int r = (warp & 3) * 32;
        const uint64_t policy = l2_evict_first();
        for (int t = 0; t < count; t++) {
            int tile = Mix ? waves.tile(t,Mix == 2) : first + t * g.workers;
            bool narrow = Mix && waves.narrow(t,Mix == 2);
            const int row = ((One ? int(blockIdx.y) : tile / g.cols) * G + rank) * 128 + r;
            const int col = (One ? first : tile % g.cols) * W + (narrow ? (first & 1) * 128 : 0);
            bool last = t + 1 == count;
            mbar_wait(mb + (ready + (t & 1)) * 8, (t >> 1) & 1);
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll
            for (int j = 0; j < (W + 63) / 64; j++) {
                int x = j * 64 + (warp >> 2) * 32;
                if (x >= W || (narrow && x >= 128)) continue;
                uint32_t v[32];
                read32((r << 16) + (t & 1) * 256 + x, v);
                // On the final tile all operand stages are free. Earlier stores share one box per warp.
                uint32_t src = mem + (last ? j * 8 * BOX_BYTES : stages * 2 * UNIT) + warp * BOX_BYTES;
                if (!last && !lane) store_wait();
                __syncwarp();
                bool half = x + 32 > W;
                int stride = half ? 64 : 128;
                auto *line = raw + (src - origin) + lane * stride;
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    if (i * 16 < stride) {
                        int idx = i ^ ((lane * stride / 128) & (stride / 16 - 1));
                        *reinterpret_cast<uint4 *>(line + idx * 16) = make_uint4(v[4*i], v[4*i+1], v[4*i+2], v[4*i+3]);
                    }
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncwarp();
                if (!lane) tma_store(half ? &tail : &c, col + x, row, src, policy);
            }
            asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
            __syncwarp();
            if (!lane) {
                if (last) mbar_arrive(mb + finish * 8);
                else if (t + 2 < count) {
                    uint32_t release = mb + (consumed + (t & 1)) * 8;
                    if constexpr (G == 2) mbar_arrive_block0(release);
                    else mbar_arrive(release);
                }
            }
        }
        if (!lane) store_wait();
    }
}

struct Kernel {
    Grid g;
    CUtensorMap a, b, c, tail;
    void (*run)(const Kernel &, cudaStream_t);
};

template<int G, int W, bool NT, bool One, bool Striped, int Mix>
inline void launch(const Kernel &p, cudaStream_t stream) {
    dim3 blocks = One ? dim3(p.g.cols * G, p.g.rows) : dim3(p.g.workers * G);
    constexpr int threads = ((W == 32 ? 4 : 8) + (Striped ? 6 : 2) + 1) * 32;
    tiles<G,W,NT,One,Striped,Mix><<<blocks, threads, SMEM_BYTES, stream>>>(p.a, p.b, p.c, p.tail, p.g);
}

template<int G, int W, bool NT, bool One = false, bool Striped = false, int Mix = 0>
inline bool setup(Kernel &p, const __nv_bfloat16 *a, const __nv_bfloat16 *b, float *c, int m, int k, int n, int sms) {
    if (m < 1 || k < 1 || n < 1 || k % 8 || n % (NT ? 4 : 8) || sms < G) return false;
    p.g = grid(m, k, n, G, W, sms);
    p.a = map_2d(a, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, m, k, 128, 64);
    p.b = NT ? map_2d(b, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, n, k, W / G, 64)
             : map_2d(b, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, k, n, 64, 64);
    p.c = map_2d(c, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, m, n, 32, 32);
    p.tail = W % 32 ? map_2d(c, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, m, n, 32, 16) : p.c;
    if constexpr (Mix) {
        static_assert(G == 2 && W == 256 && !NT && !One);
        if (n % 256 || Waves(p.g,0).halves > p.g.workers) return false;
        auto maps = make_maps(a,b,c,m,n,k,0);
        if (maps.b_chunks != n / 64) return false;
        p.tail = maps.b;
    }
    if (cudaFuncSetAttribute(tiles<G,W,NT,One,Striped,Mix>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES) != cudaSuccess) return false;
    p.run = launch<G,W,NT,One,Striped,Mix>;
    return true;
}
} // namespace k27
