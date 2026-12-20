#pragma once

// Kernel 25: C (M x N, FP32) = A (M x K, BF16) * B (BF16) on the tensor cores of a Blackwell GPU (sm_100a), for any
// M and for the K and N below. It is kernel 24 without the sizes that kernel 24 had built in.
//
//   A is row-major, M x K. K must be a multiple of 8.
//   B is row-major, either K x N (BT = 0; N must be a multiple of 8) or N x K (BT = 1, the layout of the weight of
//   a linear layer, so C = A * B^T; N must be a multiple of 4).
//   The rules come from TMA, which needs every row of A, B and C to start on a multiple of 16 bytes.
//   gemm_init refuses other sizes and says which rule failed.
//
// A cluster of two blocks on two SMs computes tiles of 256 x 256 of C with tcgen05.mma.cta_group::2. Block r of the
// cluster holds rows 128r to 128r + 127 of the tile: its 128 rows of A, its half of the tile of B, and its 128 x 256
// sums in its own tensor memory.
//
// The host decides what every cluster does and passes a plan (plan25.h): for each cluster a list of items. An item
// is a tile of C, or a piece of one along k, with the step of the cluster's stream at which it starts. The cluster
// runs one stream of steps. In step s it copies one tile of A and one tile of B (64 wide along k) for each item that
// is active in s. Item i uses the sums of set i % 2 in tensor memory, so two items can be active at once. They then
// lie in the same 256 rows of C, so that one tile of A serves both, or in the same columns, so that one tile of B
// serves both, and they use the same k in every shared step. Such a step copies three tiles for two tiles of C.
//
// A tile that is cut along k has one piece that stores its sums to C and pieces that add theirs with TMA's
// reduce-add. An adding piece waits for a flag in global memory that the storing piece sets when its stores are done.
//
// Shared memory holds 12 units of 16 KB in a ring. A step with one item takes two units (A, B) and a step with two
// items takes three. Steps of one item start at an even unit and steps of two items at a multiple of three, so the
// tiles of a step never wrap around the end of the ring. At most 6 steps are loaded ahead of the tensor cores.
//
// Every thread of a block copies one word of the cluster's part of the plan to shared memory when the block starts,
// so the loops below read the items of the cluster without a trip to the L2 cache.
//
// A block has 10 warps. Warps 0 to 7 write the sums out: when an item is done, each of them reads its 32 rows x 128
// columns of the set into registers at once, and the set goes back to the tensor cores. The warps then store their
// four boxes of 32 x 32 from the registers. Lane 0 of warp 8 issues the copies of A and B, and lane 0 of warp 9 of
// block 0 issues the products for both blocks.
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <cstdlib>
#include <string>
#include <vector>

#include "plan25.h"
#include "tmem_ld.h"

namespace k25 {

constexpr int ROWS = 128;        // rows of a tile of C in one block
constexpr int KW = 64;           // width of a step along k
constexpr int UNIT = 16384;      // bytes of a tile of A, or of a whole tile of B, in one block
constexpr int UNITS = 12;        // units in the ring
constexpr int STEPS_AHEAD = 6;   // most steps that are loaded and not yet used: one pair of barriers each
constexpr int THREADS = 320;     // threads of a block
constexpr int OUT_WARPS = 8;     // warps that write the sums out
constexpr int COPY_WARP = 8, PRODUCT_WARP = 9;
constexpr int BOX_BYTES = 32 * 32 * 4; // a box of 32 x 32 sums on its way to C
constexpr int TMEM_COLUMNS = 512;      // two sets of 256 columns
constexpr int SMEM_BYTES = UNITS * UNIT + OUT_WARPS * BOX_BYTES + 1024;
constexpr int FLAGS_PER_TILE = 2 * OUT_WARPS; // one flag for each block of the pair and write-out warp
constexpr int ITEM_WORDS = 4;                 // words of an item in the plan (see Plan::words)
constexpr int ITEMS_IN_SMEM = THREADS / ITEM_WORDS; // items of a cluster that the block keeps in shared memory

struct Args {
    const uint32_t *plan; // the words of the plan: a record of stride words for every cluster
    unsigned int *flags;  // FLAGS_PER_TILE flags for every tile that is cut
    uint32_t *trace;      // only read by a build with K25_TRACE: 16 words for every block
    int M, N;             // rows and columns of C
    int num_k;            // k steps of a whole tile
    int stride;           // words of a cluster's record in the plan
    int b_chunks;         // BT 0: groups of 64 columns of B that map_B holds
    uint32_t epoch;       // number of the launch, shifted left by 4. A flag of this launch is epoch + a count
    int stagger, pace;    // cycles between the first stores of two write-out warps, and between the stores of a warp
    int defer;            // boxes (of 4) of a cluster's second to last item that wait until all copies are asked for
    int raise_mode;       // a piece that other pieces wait for: bit 0: its stores are not spread out in time,
                          // bit 1: its lines of C are not marked to leave L2 first
};

#ifdef K25_TRACE
// cycles since the thread entered the kernel, for one point of the block's run
#define K25_MARK(i) (args.trace[(size_t)blockIdx.x * 16 + (i)] = clock32() - c_entry)
#else
#define K25_MARK(i) ((void)0)
#endif

// ---- PTX
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(count));
}
// the address of the same shared memory variable in block 0 of the cluster
__device__ __forceinline__ uint32_t in_block0(uint32_t a) {
    uint32_t r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, 0;\n" : "=r"(r) : "r"(a));
    return r;
}
__device__ __forceinline__ void mbar_arrive_block0(uint32_t bar) {
    asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];\n" ::"r"(in_block0(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
    uint32_t done = 0;
    while (!done) {
        asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                     : "=r"(done)
                     : "r"(bar), "r"(parity)
                     : "memory");
    }
}
// C is written once and not read again, so with this policy on its stores L2 drops the lines of C first
__device__ __forceinline__ uint64_t l2_evict_first() {
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
    return policy;
}
__device__ __forceinline__ uint64_t l2_evict_normal() {
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;\n" : "=l"(policy));
    return policy;
}
// TMA copy of one box from shared memory to C. It has no barrier: the thread that issued it waits with store_wait
__device__ __forceinline__ void tma_store(const CUtensorMap *map, int x, int y, uint32_t src, uint64_t policy) {
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group.L2::cache_hint [%0, {%1, %2}], [%3], %4;\n" ::"l"(map), "r"(x),
                 "r"(y), "r"(src), "l"(policy)
                 : "memory");
    asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
}
// the same copy, but the box is added to what C holds
__device__ __forceinline__ void tma_add(const CUtensorMap *map, int x, int y, uint32_t src, uint64_t policy) {
    asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.bulk_group.L2::cache_hint [%0, {%1, %2}], [%3], %4;\n" ::"l"(map),
                 "r"(x), "r"(y), "r"(src), "l"(policy)
                 : "memory");
    asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
}
// wait until the stores of this thread are in global memory
__device__ __forceinline__ void store_wait_done() { asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory"); }
// wait until TMA has read the boxes of all stores of this thread, so that their buffer is free again
__device__ __forceinline__ void store_wait() { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
// what a thread wrote to shared memory before the barrier is seen by every thread of the cluster after it
__device__ __forceinline__ void cluster_sync() {
    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
// shared memory descriptor of a tile with the 128-byte swizzle. lbo and sbo are byte distances between the groups
// of the swizzle pattern
__device__ __forceinline__ uint64_t smem_desc(uint32_t addr, uint32_t lbo, uint32_t sbo) {
    return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32) |
           (1ull << 46)    // descriptor version of sm_100
           | (2ull << 61); // layout: 128-byte swizzle
}
// D (in the tensor memory of both blocks) = A * B + (accumulate ? D : 0), issued by one thread of block 0. The
// descriptors point into block 0's shared memory, and the tensor cores read the same offsets in block 1
__device__ __forceinline__ void umma(uint32_t tmem_d, uint64_t desc_a, uint64_t desc_b, uint32_t idesc, uint32_t accumulate) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %4, 0;\n"
                 " tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n}\n" ::"r"(tmem_d),
                 "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(accumulate));
}
// when all tcgen05.mma that this thread issued so far are done, the barrier at this offset gets one arrival in both blocks
__device__ __forceinline__ void umma_commit_both(uint32_t bar) {
    asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n" ::"r"(bar),
                 "h"((uint16_t)0b11)
                 : "memory");
}
__device__ __forceinline__ uint32_t load_acquire(const unsigned int *p) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void store_release(unsigned int *p, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t clock32() {
    uint32_t r;
    asm volatile("mov.u32 %0, %%clock;" : "=r"(r));
    return r;
}
__device__ __forceinline__ uint32_t timer32() {
    uint64_t r;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(r));
    return (uint32_t)r;
}

struct It {
    int row, col, s0, e, k0, width;
    uint32_t wait, raise, slot;
};
// the four words of an item, as Plan::words packs them
__device__ __forceinline__ It item_of(const uint32_t *p) {
    It r;
    const uint32_t a = p[1], b = p[2], c = p[3];
    r.s0 = (int)p[0], r.e = r.s0 + (int)(a & 0xFFFFF);
    r.wait = (a >> 20) & 15, r.raise = (a >> 24) & 15, r.width = (a >> 28) & 1 ? 128 : 256;
    r.k0 = (int)(b & 0xFFFFF), r.slot = b >> 20;
    r.row = (int)(c & 0xFFFF) << 8, r.col = (int)(c >> 16) << 7;
    return r;
}

// map_B: BT 0: B as [group of 64 columns][row][column in the group], copied in boxes of 2 groups x 64 rows, so one
//              instruction brings 64 k x 128 columns. BT 1: B as N x K, copied in boxes of 128 rows x 64.
// map_B2: BT 0: B as K x N in boxes of 64 x 64, for tiles at the right edge of B and for narrow tiles.
//         BT 1: B as N x K in boxes of 64 x 64, for narrow tiles.
template <int BT>
__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(THREADS)
gemm(const __grid_constant__ CUtensorMap map_A, const __grid_constant__ CUtensorMap map_B, const __grid_constant__ CUtensorMap map_B2,
     const __grid_constant__ CUtensorMap map_C, const Args args) {
    extern __shared__ uint8_t smem_raw[];
    // the same offsets in both blocks. Only block 0's full and tmem_empty are used
    __shared__ __align__(8) uint64_t full[STEPS_AHEAD];  // full[j]: the tiles of a step have arrived in both blocks
    __shared__ __align__(8) uint64_t empty[STEPS_AHEAD]; // empty[j]: the tensor cores are done with the tiles of a step
    __shared__ __align__(8) uint64_t tmem_full[2];       // tmem_full[a]: the sums in set a are done
    __shared__ __align__(8) uint64_t tmem_empty[2];      // tmem_empty[a]: warps 0 to 7 of both blocks have read set a
    __shared__ __align__(8) uint64_t loads_done;         // this block's copy thread has asked for all its tiles
    __shared__ uint32_t tmem_base;
    __shared__ uint32_t rec[THREADS]; // the first ITEMS_IN_SMEM items of this cluster
#ifdef K25_TRACE
    const uint32_t c_entry = clock32();
    if (threadIdx.x == 0) args.trace[(size_t)blockIdx.x * 16 + 12] = timer32();
#endif

    const uint32_t smem0 = (uint32_t)__cvta_generic_to_shared(smem_raw);
    const uint32_t smem = (smem0 + 1023) & ~1023u;
    auto addr = [&](uint64_t *p) { return (uint32_t)__cvta_generic_to_shared(p); };

    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    uint32_t rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(rank));
    const int cluster = blockIdx.x / 2;
    const uint32_t *my = args.plan + (size_t)cluster * (size_t)args.stride; // word 0: items, from word 4: the items
    const int n_items = (int)my[0];
    if (n_items == 0) return; // the plan has no work for this cluster. Both of its blocks leave here
    rec[threadIdx.x] = my[4 + threadIdx.x];
    // item t of this cluster. Only a cluster with more than ITEMS_IN_SMEM items reads the later ones from the plan
    auto item = [&](int t) -> It {
        if (t < ITEMS_IN_SMEM) return item_of(rec + ITEM_WORDS * t);
        return item_of(my + 4 + ITEM_WORDS * t);
    };

    if (threadIdx.x == 0) {
        for (int s = 0; s < STEPS_AHEAD; s++) {
            mbar_init(addr(&full[s]), 2); // one arrival from the copy thread of each block
            mbar_init(addr(&empty[s]), 1);
        }
        for (int a = 0; a < 2; a++) {
            mbar_init(addr(&tmem_full[a]), 1);
            mbar_init(addr(&tmem_empty[a]), 2 * OUT_WARPS); // one arrival from each write-out warp of both blocks
        }
        mbar_init(addr(&loads_done), 1);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    // The only cluster barrier. After it both blocks have started, their barriers exist and rec is filled
    cluster_sync();
    if (threadIdx.x == 0) K25_MARK(0);
    if (warp == PRODUCT_WARP) {
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;\n" ::"r"(
                         (uint32_t)__cvta_generic_to_shared(&tmem_base)),
                     "r"(TMEM_COLUMNS));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;\n");
    }
    // the whole tensor memory is allocated, so it starts at column 0: set a is columns 256a to 256a + 255

    if (warp == COPY_WARP) {
        if (lane == 0) {
            // This thread sets the pace of the steps with one item: the tensor cores take about 514 cycles for such
            // a step, and a thread needs about six cycles for an instruction. Its loop is therefore kept short:
            // running values for the unit, the barrier and k, and a rule for the room in the ring that needs no
            // count of units
            const int A1 = UNITS / 2 < STEPS_AHEAD ? UNITS / 2 : STEPS_AHEAD, A2 = UNITS / 3;
            const uint32_t full0 = in_block0(addr(&full[0])), empty0 = addr(&empty[0]);
            const uint32_t k_end = (uint32_t)args.num_k * KW;
            uint32_t u = 0;            // the next free unit
            uint32_t j8 = 0;           // 8 * barrier of the next step
            int w = 0;                 // the tensor cores are done with all steps before w
            uint32_t w8 = 0, wpar = 0; // 8 * barrier of step w and the phase of that use
            // A region is a run of steps of the same size. change: the first step of this region, before: of the one before
            int change = -(1 << 20), before = -(1 << 20), size_now = 0;
            int s = 0;
            uint32_t kx = 0; // first k of step s
            // where the tiles of a step come from: the rows of A and the place and kind of the tile of B of the
            // current item, and the third tile of a step with two items
            int row_a = 0, b_at = 0, b_kind = 0, row_a2 = 0, b_at2 = 0, b_kind2 = 0;
            const CUtensorMap *b_map = &map_B, *b_map2 = &map_B; // BT 1: the map of the tile of B
            uint32_t bytes1 = 0, bytes2 = 0;
            bool third_is_b = false;
            // kind 0: a whole tile of B in one copy. kind 1: two boxes of 64 columns. kind 2: one box (a narrow tile)
            auto place_b = [&](const It &c, int &at, int &kind, const CUtensorMap *&map) -> uint32_t {
                if (c.width != 256) {
                    at = c.col + (int)rank * 64, kind = 2, map = &map_B2;
                    return UNIT / 2;
                }
                at = c.col + (int)rank * 128, kind = 0, map = &map_B;
                if (BT == 0) {
                    if ((at >> 6) + 2 <= args.b_chunks) at >>= 6;
                    else kind = 1;
                }
                return UNIT;
            };
            auto copy_a = [&](uint32_t dst, int row, uint32_t fb) {
                asm volatile("cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes "
                             "[%0], [%1, {%2, %3}], [%4];\n" ::"r"(dst),
                             "l"(&map_A), "r"(kx), "r"(row), "r"(fb)
                             : "memory");
            };
            // common: the tile of B is whole and comes in one copy. The loops below have a copy of their own for
            // this case, without a branch on the kind of the tile
            auto copy_b = [&](uint32_t dst, int at, int kind, const CUtensorMap *map, uint32_t fb, const bool common) {
                if (BT) {
                    asm volatile("cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes "
                                 "[%0], [%1, {%2, %3}], [%4];\n" ::"r"(dst),
                                 "l"(map), "r"(kx), "r"(at), "r"(fb)
                                 : "memory");
                } else if (common || kind == 0) {
                    asm volatile("cp.async.bulk.tensor.3d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes "
                                 "[%0], [%1, {%5, %2, %3}], [%4];\n" ::"r"(dst),
                                 "l"(&map_B), "r"(kx), "r"(at), "r"(fb), "r"(0)
                                 : "memory");
                } else {
                    asm volatile("cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes "
                                 "[%0], [%1, {%2, %3}], [%4];\n" ::"r"(dst),
                                 "l"(&map_B2), "r"(at), "r"(kx), "r"(fb)
                                 : "memory");
                    if (kind == 1)
                        asm volatile("cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes "
                                     "[%0], [%1, {%2, %3}], [%4];\n" ::"r"(dst + UNIT / 2),
                                     "l"(&map_B2), "r"(at + 64), "r"(kx), "r"(fb)
                                     : "memory");
                }
            };
            // Asks for the tiles of step s. First it waits until the tensor cores are done with step s - ahead, so
            // that at most ahead steps are loaded and not yet used
            auto load = [&](const bool two, int ahead, const bool common) {
                while (w + ahead <= s) {
                    mbar_wait(empty0 + w8, wpar);
                    w++;
                    w8 += 8;
                    if (w8 == 8 * STEPS_AHEAD) {
                        w8 = 0;
                        wpar ^= 1;
                    }
                }
                const uint32_t fb = full0 + j8;
                const uint32_t dst = smem + u * UNIT;
                asm volatile("mbarrier.arrive.expect_tx.shared::cluster.b64 _, [%0], %1;\n" ::"r"(fb), "r"(two ? bytes2 : bytes1)
                             : "memory");
                copy_a(dst, row_a, fb);
                copy_b(dst + UNIT, b_at, b_kind, b_map, fb, common);
                if (two) {
                    // the third tile: the two items lie in the same rows of C and share the tile of A, or they lie
                    // in the same columns and share the tile of B
                    if (third_is_b) copy_b(dst + 2 * UNIT, b_at2, b_kind2, b_map2, fb, common);
                    else copy_a(dst + 2 * UNIT, row_a2, fb);
                }
                u += two ? 3 : 2;
                if (u == UNITS) u = 0;
                j8 += 8;
                if (j8 == 8 * STEPS_AHEAD) j8 = 0;
                s++;
                kx += KW;
                if (kx == k_end) kx = 0;
            };
            K25_MARK(1);
            It nxt = item(0);
            for (int lo = 0; lo < n_items; lo++) {
                const It cur = nxt;
                int s0n = 1 << 30; // the step at which the next item starts
                row_a = cur.row + (int)rank * ROWS;
                bytes1 = UNIT + place_b(cur, b_at, b_kind, b_map);
                if (lo + 1 < n_items) {
                    nxt = item(lo + 1);
                    s0n = nxt.s0;
                    third_is_b = nxt.row == cur.row;
                    if (third_is_b) bytes2 = bytes1 + place_b(nxt, b_at2, b_kind2, b_map2);
                    else row_a2 = nxt.row + (int)rank * ROWS, bytes2 = bytes1 + UNIT;
                }
                {
                    // the k of step s of this item. An item wraps around after the last k step
                    uint32_t k = (uint32_t)(cur.k0 + (s - cur.s0));
                    if (k >= (uint32_t)args.num_k) k -= (uint32_t)args.num_k;
                    kx = k * KW;
                }
                const int end1 = min(cur.e, s0n);
                // How far ahead of the tensor cores a step may be loaded. Deep in a region all the steps in the ring
                // have its size, and A1 or A2 of them fit. At the start of a region the ring still holds steps of
                // the other size, and the first step of the region may have left one or two units unused in front
                // of it. Fewer steps fit then: ah, for the first A1 or A2 steps of the region. If the region before
                // was shorter than the ring is deep, the count is not worked out and the steps go one at a time
                if (s < end1) {
                    int ah = A1;
                    if (size_now != 2) {
                        if (size_now) {
                            before = change;
                            change = s;
                            ah = change - before >= STEPS_AHEAD ? min(A2, A1) : 1;
                        }
                        size_now = 2;
                        u += u & 1; // steps of one item start at an even unit
                        if (u == UNITS) u = 0;
                    } else if (s < change + A1)
                        ah = change - before >= STEPS_AHEAD ? min(A2, A1) : 1;
                    const int head = change + A1;
                    if (BT || b_kind == 0)
                        while (s < end1) load(false, s < head ? ah : A1, true);
                    else
                        while (s < end1) load(false, s < head ? ah : A1, false);
                }
                if (s < cur.e) {
                    int ah = A2;
                    if (size_now != 3) {
                        if (size_now) {
                            before = change;
                            change = s;
                            ah = change - before >= STEPS_AHEAD ? max(A2 - 1, 1) : 1;
                        }
                        size_now = 3;
                        const uint32_t r3 = u - 3 * ((u * 11) >> 5); // u % 3 for u < 12
                        u += r3 ? 3 - r3 : 0;                        // steps of two items start at a multiple of three
                        if (u >= UNITS) u -= UNITS;
                    } else if (s < change + A2)
                        ah = change - before >= STEPS_AHEAD ? max(A2 - 1, 1) : 1;
                    const int head = change + A2;
                    if (BT || (b_kind == 0 && (!third_is_b || b_kind2 == 0)))
                        while (s < cur.e) load(true, s < head ? ah : A2, true);
                    else
                        while (s < cur.e) load(true, s < head ? ah : A2, false);
                }
            }
            asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(addr(&loads_done)) : "memory");
            K25_MARK(2);
        }
    } else if (warp == PRODUCT_WARP) {
        if (rank == 0 && lane == 0) {
            // This loop issues the products for both SMs. A product takes the tensor cores 128 cycles, and the
            // thread can run only a little ahead of them. What it does between the last product of a step and the
            // first product of the next must fit in that lead, so the loops are kept short: running offsets and
            // nothing about items inside them
            const uint32_t full0 = addr(&full[0]), empty0 = addr(&empty[0]);
            // descriptors of a tile of A in unit 0 and of a tile of B in unit 1. They count in 16 bytes.
            // BT 0: B lies in groups of 64 columns, each 64 rows (k) of 128 bytes. BT 1: B lies as A does
            const uint64_t da0 = smem_desc(smem, 16, 1024);
            const uint64_t db0 = BT == 0 ? smem_desc(smem + UNIT, KW * 128, 1024) : smem_desc(smem + UNIT, 16, 1024);
            const uint32_t DB = BT == 0 ? 128 : 2; // 16 k further in a tile of B, in descriptor counts
            // instruction descriptor of tcgen05.mma kind::f16: FP32 sums, BF16 A and B, A K-major, M = 256 over the
            // two blocks. BT 0: B MN-major. The width of the tile is added for each item
            const uint32_t idesc0 = (1u << 4) | (1u << 7) | (1u << 10) | (BT == 0 ? 1u << 16 : 0u) | ((uint32_t)(256 >> 4) << 24);
            const uint32_t wrap = (uint32_t)UNITS << 10; // the ring in descriptor counts: 1024 for a unit
            uint32_t o = 0;                              // the first unit of the step, in descriptor counts
            uint32_t j8 = 0, phase = 0;                  // 8 * barrier of the step, and its phase
            int s = 0;
            It nxt = item(0);
            for (int lo = 0; lo < n_items; lo++) {
                const It cur = nxt;
                int s0n = 1 << 30;
                // In a step of two items the tiles are in units 0, 1 and 2 of the step. Items in the same rows of C
                // share the tile of A in unit 0, and the second item has its tile of B in unit 2. Items in the same
                // columns share the tile of B in unit 1, and the second item has its tile of A in unit 2
                uint32_t oa2 = 0, ob2 = 1024, idesc_b = idesc0;
                if (lo + 1 < n_items) {
                    nxt = item(lo + 1);
                    s0n = nxt.s0;
                    idesc_b = idesc0 | ((uint32_t)(nxt.width >> 3) << 17);
                    if (nxt.row != cur.row) {
                        oa2 = 2048;
                        ob2 = 0;
                    }
                }
                const uint32_t idesc_a = idesc0 | ((uint32_t)(cur.width >> 3) << 17);
                const int a = lo & 1;
                const uint32_t tmem_a = a * 256, tmem_b = (a ^ 1) * 256;
                // an item that starts here: the write-out warps of both blocks must have read its set out.
                // Set a is used by items a, a + 2, ..., so item lo is its (lo / 2)-th use
                if (s == cur.s0 && lo >= 2) {
                    mbar_wait(addr(&tmem_empty[a]), ((lo >> 1) - 1) & 1);
                    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                }
                const int end1 = min(cur.e, s0n);
                if (s < end1) {
                    if ((o >> 10) & 1) {
                        o += 1024;
                        if (o == wrap) o = 0;
                    }
                    for (; s < end1; s++) {
                        mbar_wait(full0 + j8, phase);
#ifdef K25_TRACE
                        if (s == 0) K25_MARK(3);
#endif
                        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                        const uint64_t da = da0 + o, db = db0 + o;
                        umma(tmem_a, da, db, idesc_a, s > cur.s0 ? 1u : 0u);
                        umma(tmem_a, da + 2, db + DB, idesc_a, 1u);
                        umma(tmem_a, da + 4, db + 2 * DB, idesc_a, 1u);
                        umma(tmem_a, da + 6, db + 3 * DB, idesc_a, 1u);
                        umma_commit_both(empty0 + j8);
                        o += 2048;
                        if (o == wrap) o = 0;
                        j8 += 8;
                        if (j8 == 8 * STEPS_AHEAD) {
                            j8 = 0;
                            phase ^= 1;
                        }
                    }
                }
                if (s < cur.e) {
                    // The next item starts in this step, in the other set, which the item before this one used.
                    // The write-out warps read that set out while the four products of this item run, so the
                    // thread asks for it only after it has issued them
                    bool need_set = lo >= 1;
                    const uint32_t set_bar = addr(&tmem_empty[a ^ 1]), set_par = (((lo + 1) >> 1) - 1) & 1;
                    const uint32_t uu = o >> 10, r3 = uu - 3 * ((uu * 11) >> 5);
                    if (r3) {
                        o += (3 - r3) << 10;
                        if (o == wrap) o = 0;
                    }
                    const int last = cur.e - 1;
                    for (; s <= last; s++) {
                        mbar_wait(full0 + j8, phase);
#ifdef K25_TRACE
                        if (s == 0) K25_MARK(3);
#endif
                        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                        const uint64_t da = da0 + o, db = db0 + o, da2 = da + oa2, db2 = db + ob2;
                        // the products of this item come first, so that its sums are done as early as possible
                        umma(tmem_a, da, db, idesc_a, s > cur.s0 ? 1u : 0u);
                        umma(tmem_a, da + 2, db + DB, idesc_a, 1u);
                        umma(tmem_a, da + 4, db + 2 * DB, idesc_a, 1u);
                        umma(tmem_a, da + 6, db + 3 * DB, idesc_a, 1u);
                        if (s == last) umma_commit_both(addr(&tmem_full[a]));
                        if (need_set) {
                            mbar_wait(set_bar, set_par);
                            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                            need_set = false;
                        }
                        umma(tmem_b, da2, db2, idesc_b, s > s0n ? 1u : 0u);
                        umma(tmem_b, da2 + 2, db2 + DB, idesc_b, 1u);
                        umma(tmem_b, da2 + 4, db2 + 2 * DB, idesc_b, 1u);
                        umma(tmem_b, da2 + 6, db2 + 3 * DB, idesc_b, 1u);
                        umma_commit_both(empty0 + j8);
                        o += 3072;
                        if (o == wrap) o = 0;
                        j8 += 8;
                        if (j8 == 8 * STEPS_AHEAD) {
                            j8 = 0;
                            phase ^= 1;
                        }
                    }
                } else {
                    // tmem_full[a] of both blocks gets its arrival when all the products of this item are done
                    umma_commit_both(addr(&tmem_full[a]));
                }
            }
            K25_MARK(4);
        }
    } else {
        const uint64_t evict_first = l2_evict_first(), evict_normal = l2_evict_normal();
        const bool mark = warp == 0 && lane == 0; // only used by a build with K25_TRACE
        (void)mark;
        // this warp's part of a tile: 32 rows of the block and 128 columns
        const int r0 = (warp & 3) * 32, c0 = (warp >> 2) * 128;
        // its buffer of 4 KB for the boxes of every item but the last
        const uint32_t buf = smem + UNITS * UNIT + warp * BOX_BYTES;
        // The stagger and the pause are given in cycles of the SM's clock. Under the power cap the clock is slower,
        // and the copies and the stores slow down with it, so a pause that is right in cycles stays right. The warp
        // measures the length of a cycle from here to the end of the cluster's first item
        const uint32_t c_in = clock32(), t_in = timer32();
        float ns_per_cycle = 1.0f;
        for (int t = 0; t < n_items; t++) {
            const It w = item(t);
            const int row = w.row + (int)rank * ROWS + r0, col = w.col + c0;
            const int a = t & 1, use = t >> 1;
            mbar_wait(addr(&tmem_full[a]), use & 1);
            __syncwarp();
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
            const bool last = t + 1 == n_items; // the cluster's last item
            // the length of a cycle is only needed for the pauses, and the last item has none
            if (t == 0 && !last) ns_per_cycle = (float)(timer32() - t_in) / (float)(clock32() - c_in);
#ifdef K25_TRACE
            if (last && mark) K25_MARK(5);
#endif
            // the columns of this warp that lie in the tile and in C end before col_end
            const int col_end = min(args.N, w.col + w.width);
            const bool any = row < args.M && col < col_end;
            // The sums go into registers at once, and the tensor cores may start the item two after this one in set a
            uint32_t v[128];
            if (any) tmem_ld_128((uint32_t)(a * 256 + c0) + ((uint32_t)r0 << 16), v);
            if (t + 2 < n_items) {
                asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
                if (lane == 0) mbar_arrive_block0(addr(&tmem_empty[a]));
            }
            // Nothing of this warp's part of the tile lies in C. The same warp of every other piece of the tile sees
            // the same, so no flag is set or waited for
            if (!any) continue;
            unsigned int *flag = args.flags + ((w.slot * 2 + rank) * OUT_WARPS + warp);
            // an adding piece waits until the same warp of the piece before it (the same part of C) has its sums in C
            if (w.wait) {
                if (lane == 0) {
                    const uint32_t want = args.epoch | w.wait;
                    while (load_acquire(flag) != want) {
                    }
                    asm volatile("fence.proxy.async;\n" ::: "memory");
                }
                __syncwarp();
            }
#ifdef K25_TRACE
            if (last && mark) K25_MARK(6);
#endif
            // The stores of an item are spread out in time, which keeps them out of the way of the copies. The last
            // item has no copies beside it. The second to last item often ends while the last item runs alone. Those
            // steps need all that an SM can copy, and every store then delays them, so some of its boxes wait until
            // the copy thread has asked for all tiles
            // A piece that other pieces wait for does not wait: its flag would be raised late
            const int first_late = (args.defer && t + 2 == n_items && !w.raise) ? 4 - min(args.defer, 4) : 4; // the first box that waits
            const bool paced = !last && !(w.raise && (args.raise_mode & 1));
            // lines of C that an adding piece reads again soon may stay in L2 as other lines do
            const uint64_t policy = (w.raise && (args.raise_mode & 2)) ? evict_normal : evict_first;
            if (paced && first_late > 0 && warp && args.stagger) __nanosleep((uint32_t)((float)(args.stagger * warp) * ns_per_cycle));
#pragma unroll
            for (int b = 0; b < 4; b++) {
                if (b == first_late) {
                    mbar_wait(addr(&loads_done), 0);
                    __syncwarp();
                }
                const bool in_c = col + 32 * b < col_end; // TMA would drop a box outside C anyway
                // at the end the units of A and B are free, so each of the 32 boxes gets 4 KB of its own there
                const uint32_t src = last ? smem + (warp * 4 + b) * BOX_BYTES : buf;
                uint8_t *line = smem_raw + (src - smem0) + lane * 128;
                if (!last && lane == 0) store_wait();
                __syncwarp();
                if (in_c) {
#pragma unroll
                    for (int i = 0; i < 8; i++)
                        *reinterpret_cast<float4 *>(line + ((i ^ (lane & 7)) << 4)) =
                            make_float4(__uint_as_float(v[32 * b + 4 * i]), __uint_as_float(v[32 * b + 4 * i + 1]),
                                        __uint_as_float(v[32 * b + 4 * i + 2]), __uint_as_float(v[32 * b + 4 * i + 3]));
                }
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                __syncwarp();
                if (lane == 0) {
                    if (in_c) {
                        if (w.wait) tma_add(&map_C, col + 32 * b, row, src, policy);
                        else tma_store(&map_C, col + 32 * b, row, src, policy);
                    }
                    if (paced && in_c && b + 1 < first_late && args.pace) __nanosleep((uint32_t)((float)args.pace * ns_per_cycle));
                }
            }
            // once the sums of this piece are in global memory, tell the piece that waits for it
#ifdef K25_TRACE
            if (last && mark) K25_MARK(7);
#endif
            if (w.raise && lane == 0) {
                store_wait_done();
                asm volatile("fence.proxy.async;\n" ::: "memory");
                store_release(flag, args.epoch | w.raise);
#ifdef K25_TRACE
                if (last && mark) K25_MARK(10);
#endif
            }
        }
        // the buffer must stay until TMA has read the last box
        if (lane == 0) store_wait();
#ifdef K25_TRACE
        if (mark) K25_MARK(8);
#endif
    }

    asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) K25_MARK(9);
    if (warp == 0) asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n" ::"r"(0), "r"(TMEM_COLUMNS));
#ifdef K25_TRACE
    if (threadIdx.x == 0) {
        K25_MARK(11);
        args.trace[(size_t)blockIdx.x * 16 + 13] = timer32();
    }
#endif
}

// ---- the host side
// How to call the kernel:
//
//     k25::Options o;
//     o.groups = k25::l2_groups(k25::device_clusters()); // optional, once for a device: see l2_groups below
//     k25::Gemm g;
//     std::string why;
//     if (!k25::gemm_init(g, M, N, K, bt, o, &why)) { /* the sizes are not supported: why says which rule */ }
//     const k25::Maps maps = k25::make_maps(A, B, C, M, N, K, bt); // for these three buffers
//     k25::gemm_launch(g, maps, stream);                           // as often as needed, one launch at a time
//     k25::gemm_free(g);
//
// A Gemm belongs to one size and one layout of B. make_plan with its check takes the host 0.05 ms for C of
// 4096 x 4096 and up to 2 ms for the largest sizes in the bench (16,384 tiles), and the plan takes 100 to 260 KB on
// the device. The maps belong to the addresses of A, B and C.
struct Maps {
    CUtensorMap a, b, b2, c;
    int b_chunks = 0; // layout K x N: groups of 64 columns of B that map b holds. 0: every tile takes boxes of map b2
};

// a tensor map for TMA: a rows x cols row-major matrix, copied in boxes of box_rows x box_cols
inline CUtensorMap map_2d(const void *X, CUtensorMapDataType type, size_t rows, size_t cols, int box_rows, int box_cols) {
    const int elem = type == CU_TENSOR_MAP_DATA_TYPE_FLOAT32 ? 4 : 2, row_bytes = box_cols * elem;
    const CUtensorMapSwizzle swizzle =
        row_bytes == 32 ? CU_TENSOR_MAP_SWIZZLE_32B : row_bytes == 64 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B;
    cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows}, strides[1] = {(cuuint64_t)cols * elem};
    cuuint32_t box[2] = {(cuuint32_t)box_cols, (cuuint32_t)box_rows}, es[2] = {1, 1};
    CUtensorMap m;
    const CUresult r = cuTensorMapEncodeTiled(&m, type, 2, (void *)X, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle,
                                              CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (r != CUDA_SUCCESS) {
        fprintf(stderr, "k25: cuTensorMapEncodeTiled failed with %d (rows %zu cols %zu)\n", (int)r, rows, cols);
        abort();
    }
    return m;
}

// The maps of one call. bt 0: B is K x N row-major. bt 1: B is N x K row-major
inline Maps make_maps(const __nv_bfloat16 *A, const __nv_bfloat16 *B, float *C, int M, int N, int K, int bt) {
    const CUtensorMapDataType bf = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
    Maps m;
    m.a = map_2d(A, bf, M, K, ROWS, KW);
    m.c = map_2d(C, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, M, N, 32, 32);
    if (bt) {
        m.b = map_2d(B, bf, N, K, 128, KW);
        m.b2 = map_2d(B, bf, N, K, 64, KW);
    } else {
        m.b2 = map_2d(B, bf, K, N, KW, 64);
        // B as [group of 64 columns][row][column in the group], with no copy of B. Only whole groups are in the map,
        // so a copy never reads past the end of a row of B
        cuuint64_t dims[3] = {64, (cuuint64_t)K, (cuuint64_t)(N / 64 > 0 ? N / 64 : 1)}, strides[2] = {(cuuint64_t)N * 2, 128};
        cuuint32_t box[3] = {64, 64, 2}, es[3] = {1, 1, 1};
        m.b = m.b2;
        if (N >= 128 && cuTensorMapEncodeTiled(&m.b, bf, 3, (void *)B, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                               CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS)
            m.b_chunks = N / 64;
        else m.b = m.b2;
    }
    return m;
}

// A plan on the device, for one size of C and one layout of B. It can be used for any A, B and C of that size,
// by one launch at a time (the flags of the cut tiles belong to the launch)
struct Gemm {
    Plan plan;
    int bt = 0, blocks = 0;
    uint32_t *d_plan = nullptr;
    unsigned int *d_flags = nullptr;
    Args args{};
    uint32_t launches = 0;
};

inline int device_clusters() {
    int dev = 0, sms = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    return sms / 2;
}

// ---- which clusters use which half of the L2 cache
// The L2 cache of a B200 has two halves, and an SM reads through one of them. A line that one half holds is slower
// to read for an SM of the other half. Warp 0 of block b reads n lines of 128 bytes one after the other. The address
// of a read depends on the value read before it, so the time is n times the latency of a read
constexpr int PROBE_SMEM = 4096;
__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(64) probe_latency(const uint8_t *base, const uint32_t *first, int n, uint32_t *out) {
    extern __shared__ uint8_t smem[];
    if (threadIdx.x >= 32) return;
    const uint32_t f = first[blockIdx.x];
    if (f == 0xFFFFFFFFu) return;
    uint32_t idx = f + threadIdx.x * 16;
    uint64_t t0, t1;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    for (int i = 0; i < n; i++) {
        const uint32_t v = *(const volatile uint32_t *)(base + (size_t)idx * 128);
        idx += 1 + (v & 0);
    }
    t1 = t0;
    if (idx != 0xFFFFFFFFu) asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
    if (threadIdx.x == 0) out[blockIdx.x] = (uint32_t)(t1 - t0);
    smem[threadIdx.x] = 1;
}

// The lists of clusters for Options::groups: the clusters that read through the same half of L2 as cluster 0, and
// the others. One list with all clusters if the device shows no such halves, or if a cluster lies across them.
// Block 0 first reads lines for every block, so that its half of L2 holds them. Then every block reads its lines,
// and the blocks of the other half take longer. Each of three tries uses memory that nothing has touched before,
// and the majority decides. The call takes some milliseconds and is needed once for a device.
// It relies on the blocks of a launch with the same number of blocks landing on the same SMs each time
inline std::vector<std::vector<int>> l2_groups(int clusters, bool print = false) {
    const int blocks = 2 * clusters, lines = 512, reads = 16;
    const size_t region = (size_t)blocks * lines * 128;
    std::vector<std::vector<int>> all(1);
    for (int c = 0; c < clusters; c++) all[0].push_back(c);
    uint32_t *first = nullptr, *out = nullptr;
    if (cudaFuncSetAttribute(probe_latency, cudaFuncAttributeMaxDynamicSharedMemorySize, PROBE_SMEM) != cudaSuccess ||
        cudaMalloc(&first, blocks * 4) != cudaSuccess || cudaMalloc(&out, blocks * 4) != cudaSuccess)
        return all;
    std::vector<uint32_t> f(blocks), o(blocks);
    std::vector<int> votes(blocks, 0);
    std::vector<uint8_t *> regions;
    bool ok = true, halves = true;
    for (int rep = 0; rep < 3 && ok; rep++) {
        uint8_t *R = nullptr;
        if (cudaMalloc(&R, region) != cudaSuccess) {
            ok = false;
            break;
        }
        regions.push_back(R);
        for (int b = 0; b < blocks; b++) {
            std::fill(f.begin(), f.end(), 0xFFFFFFFFu);
            f[0] = (uint32_t)(b * lines);
            ok = ok && cudaMemcpy(first, f.data(), blocks * 4, cudaMemcpyHostToDevice) == cudaSuccess;
            probe_latency<<<blocks, 64, PROBE_SMEM>>>(R, first, reads, out);
        }
        for (int b = 0; b < blocks; b++) f[b] = (uint32_t)(b * lines);
        ok = ok && cudaMemcpy(first, f.data(), blocks * 4, cudaMemcpyHostToDevice) == cudaSuccess;
        probe_latency<<<blocks, 64, PROBE_SMEM>>>(R, first, reads, out);
        ok = ok && cudaMemcpy(o.data(), out, blocks * 4, cudaMemcpyDeviceToHost) == cudaSuccess;
        if (!ok) break;
        const uint32_t lo = *std::min_element(o.begin(), o.end()), hi = *std::max_element(o.begin(), o.end());
        for (int b = 0; b < blocks; b++) votes[b] += o[b] > (lo + hi) / 2;
        // without two halves all blocks take about the same time
        if (2 * hi < 3 * lo) halves = false;
        if (print) printf("probe %d: latency of a warm line, ns per read: fastest %u, slowest %u\n", rep, lo / reads, hi / reads);
    }
    for (uint8_t *R : regions) cudaFree(R);
    cudaFree(first);
    cudaFree(out);
    if (!ok || !halves) return all;
    std::vector<std::vector<int>> lists(2);
    for (int c = 0; c < clusters; c++) {
        const int g0 = votes[2 * c] >= 2, g1 = votes[2 * c + 1] >= 2;
        if (g0 != g1) return all; // the two blocks of a cluster in different halves: the lists would not help
        lists[g0].push_back(c);
    }
    if (lists[0].empty() || lists[1].empty()) return all;
    return lists;
}

// Copies g.plan to the device and sets the arguments of the launches. The plan may come from make_plan or from
// other code, if check_plan accepts it
inline bool gemm_upload(Gemm &g, int bt, std::string *why) {
    auto fail = [&](const std::string &s) {
        if (why) *why = s;
        return false;
    };
    const Plan &p = g.plan;
    if (p.K % 8) return fail("K must be a multiple of 8, so that every row of A starts on 16 bytes");
    if (!bt && p.N % 8) return fail("N must be a multiple of 8 for B stored as K x N, so that every row of B starts on 16 bytes");
    if (p.N % 4) return fail("N must be a multiple of 4, so that every row of C starts on 16 bytes");
    if (!p.packable(why)) return false;
    g.bt = bt;
    int top = 0;
    for (int c = 0; c < p.clusters; c++)
        if (!p.c[c].empty()) top = c + 1;
    g.blocks = 2 * top;
    const std::vector<uint32_t> w = p.words();
    const size_t flags = (size_t)std::max(1, p.slots) * FLAGS_PER_TILE;
    if (cudaMalloc(&g.d_plan, w.size() * 4) != cudaSuccess || cudaMalloc(&g.d_flags, flags * 4) != cudaSuccess) return fail("cudaMalloc");
    if (cudaMemcpy(g.d_plan, w.data(), w.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess || cudaMemset(g.d_flags, 0, flags * 4) != cudaSuccess)
        return fail("copy of the plan");
    static bool attr[2] = {false, false};
    if (!attr[bt ? 1 : 0]) {
        const cudaError_t e = bt ? cudaFuncSetAttribute(gemm<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES)
                                 : cudaFuncSetAttribute(gemm<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
        if (e != cudaSuccess) return fail("shared memory size");
        attr[bt ? 1 : 0] = true;
    }
    // The write-out of an item is spread over about half of the time until the next item of the cluster is done,
    // which is about 514 cycles for each k step. With 64 k steps and more these are the pauses of kernel 24
    const int budget = 257 * p.num_k;
    g.args = Args{};
    g.args.plan = g.d_plan, g.args.flags = g.d_flags, g.args.trace = nullptr;
    g.args.M = p.M, g.args.N = p.N, g.args.num_k = p.num_k, g.args.stride = p.stride(), g.args.b_chunks = 0;
    g.args.stagger = std::min(320, budget / 14), g.args.pace = std::min(1300, budget / 6), g.args.defer = 2;
    g.args.raise_mode = 0;
    g.launches = 0;
    return true;
}

// Makes the plan and copies it to the device. o.clusters 0: one cluster for every two SMs of the device.
// Returns false, with the reason in why, if the sizes are not supported or the plan breaks a rule
inline bool gemm_init(Gemm &g, int M, int N, int K, int bt, Options o, std::string *why) {
    if (o.clusters <= 0) o.clusters = device_clusters();
    if (!make_plan(M, N, K, o, g.plan, why)) return false;
    return gemm_upload(g, bt, why);
}

inline void gemm_launch(Gemm &g, const Maps &m, cudaStream_t stream = 0) {
    g.args.epoch = ++g.launches << 4;
    g.args.b_chunks = m.b_chunks;
    if (g.bt) gemm<1><<<g.blocks, THREADS, SMEM_BYTES, stream>>>(m.a, m.b, m.b2, m.c, g.args);
    else gemm<0><<<g.blocks, THREADS, SMEM_BYTES, stream>>>(m.a, m.b, m.b2, m.c, g.args);
}

inline void gemm_free(Gemm &g) {
    if (g.d_plan) cudaFree(g.d_plan);
    if (g.d_flags) cudaFree(g.d_flags);
    g.d_plan = nullptr, g.d_flags = nullptr;
}

} // namespace k25
