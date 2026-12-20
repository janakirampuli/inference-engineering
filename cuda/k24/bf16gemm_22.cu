#include "utils/cuda_utils.cuh"
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda.h>
#include <cuda_bf16.h>

// A cluster of 2 blocks on 2 SMs computes a 256 x 256 tile of C with tcgen05.mma.cta_group::2.
// The tiles of C rarely split evenly over the clusters. The tiles left over after the full rounds are cut
// into two pieces along k, which run on two clusters. The first piece stores its sums to C, and the second
// piece adds its sums to C with TMA's reduce-add, which L2 carries out.
// Kernel 21 spent about 10 us of each launch outside the products. This kernel shortens the start and the end
// of a launch: the pieces run before the whole tiles, the last write-out of a cluster does not wait for a
// free buffer, the work list has no integer division, and one cluster barrier replaces three.
// Block r of the cluster (r = 0 or 1) holds rows 128r to 128r + 127 of the tile: its 128 rows of A,
// its 128 x 256 sums in its own tensor memory, and columns 128r to 128r + 127 of the tile of B
#define BM 128  // rows of the tile of C in one block
#define BN 256  // columns of the tile of C
#define BN_HALF (BN / 2)   // columns of B that each block copies
#define BK 64   // width of the tiles of A and B along k: one 128-byte swizzled row of A
#ifndef STAGES
#define STAGES 6   // buffers of the tiles of A and B
#endif
// 6 warps: warps 0 to 3 copy the sums out of tensor memory (warp w reads rows 32w to 32w + 31)
// and write them to C with TMA, lane 0 of warp 4 issues the TMA copies of A and B,
// lane 0 of warp 5 of block 0 issues the tcgen05.mma for both blocks
#define NT 192
#define TMA_WARP 4
#define MMA_WARP 5

#define BOX_N 64   // B arrives in boxes of 64 columns, one 128-byte row each
#define A_BYTES (BM * BK * 2)
#define B_BYTES (BK * BN_HALF * 2)
#define STAGE_BYTES (A_BYTES + B_BYTES)
#define C_BYTES (32 * 32 * 4)   // a buffer of 32 x 32 sums on their way to C. Each of warps 0 to 3 has two
#define SMEM_BYTES (STAGES * STAGE_BYTES + 8 * C_BYTES + 1024)   // + 1024 to align the first tile to 1024 bytes
#define TMEM_COLS (2 * BN)      // two sets of sums: tile t of a cluster uses columns (t % 2) * BN to (t % 2) * BN + BN - 1

__device__ __forceinline__ void mbar_init(uint32_t bar, int count){
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(count));
}

// the address of the same shared memory variable in block 0 of the cluster
__device__ __forceinline__ uint32_t in_block0(uint32_t a){
    uint32_t r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, 0;\n" : "=r"(r) : "r"(a));
    return r;
}

// arrive on an mbarrier of block 0, from either block
__device__ __forceinline__ void mbar_arrive_block0(uint32_t bar){
    asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];\n" :: "r"(in_block0(bar)) : "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx_block0(uint32_t bar, uint32_t bytes){
    asm volatile("mbarrier.arrive.expect_tx.shared::cluster.b64 _, [%0], %1;\n" :: "r"(in_block0(bar)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity){
    uint32_t done = 0;
    while(!done){
        asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                     : "=r"(done) : "r"(bar), "r"(parity) : "memory");
    }
}

// TMA copy into this block's shared memory, counted on an mbarrier in block 0 (.cta_group::2 allows that)
__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* map, int x, int y, uint32_t bar){
    asm volatile("cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
                 :: "r"(dst), "l"(map), "r"(x), "r"(y), "r"(in_block0(bar)) : "memory");
}

// A, B and C together are larger than L2 (134 MB against 126 MB at 4096 cubed). C is written once and
// not read again, so with this policy on its stores L2 drops the lines of C before those of A and B
__device__ __forceinline__ uint64_t l2_evict_first(){
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
    return policy;
}

// TMA in the other direction: copy one box from shared memory to global memory.
// It has no barrier. The thread that issued it waits with tma_store_wait
__device__ __forceinline__ void tma_store_2d(const CUtensorMap* map, int x, int y, uint32_t src, uint64_t policy){
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group.L2::cache_hint [%0, {%1, %2}], [%3], %4;\n"
                 :: "l"(map), "r"(x), "r"(y), "r"(src), "l"(policy) : "memory");
    asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
}

// the same copy, but L2 adds the box to what C holds
__device__ __forceinline__ void tma_reduce_add_2d(const CUtensorMap* map, int x, int y, uint32_t src, uint64_t policy){
    asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.bulk_group.L2::cache_hint [%0, {%1, %2}], [%3], %4;\n"
                 :: "l"(map), "r"(x), "r"(y), "r"(src), "l"(policy) : "memory");
    asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
}

// wait until the stores of this thread have been written to global memory
__device__ __forceinline__ void tma_store_wait_done(){
    asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
}

// wait until TMA has read the boxes of all the stores that this thread issued, so their buffer is free again
__device__ __forceinline__ void tma_store_wait(){
    asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
}

// the same, but the newest store may still be unread. With two buffers, the one filled before it is free
__device__ __forceinline__ void tma_store_wait_but_one(){
    asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
}

// fence.mbarrier_init has already made the barriers visible to the cluster, so the arrival needs no memory fence
__device__ __forceinline__ void cluster_sync(){
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}

// shared memory descriptor of a tile with the 128-byte swizzle.
// lbo and sbo are the byte distances between groups of the swizzle pattern, see the kernel
__device__ __forceinline__ uint64_t smem_desc(uint32_t addr, uint32_t lbo, uint32_t sbo){
    return (uint64_t)((addr >> 4) & 0x3FFF)
         | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16)
         | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32)
         | (1ull << 46)    // descriptor version of sm_100
         | (2ull << 61);   // layout: 128-byte swizzle
}

// instruction descriptor of tcgen05.mma kind::f16: FP32 sums, BF16 A and B,
// A K-major (a row of A is contiguous), B MN-major (a row of B is contiguous), M = 256 over the two blocks, N = BN
constexpr uint32_t IDESC = (1u << 4)            // C format: F32
                         | (1u << 7)            // A format: BF16
                         | (1u << 10)           // B format: BF16
                         | (0u << 15)           // A major: K
                         | (1u << 16)           // B major: MN
                         | ((uint32_t)((2 * BM) >> 4) << 24);   // N is added for each tile: (width >> 3) << 17

// D (in the tensor memory of both blocks) = A * B + (accumulate ? D : 0), issued by one thread of block 0.
// The descriptors point into block 0's shared memory, and the tensor cores read the same offsets in block 1
__device__ __forceinline__ void umma(uint32_t tmem_d, uint64_t desc_a, uint64_t desc_b, uint32_t idesc, uint32_t accumulate){
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %4, 0;\n"
                 " tcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n}\n"
                 :: "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(accumulate));
}

// The work of a cluster: item i is the tile of C at rows row to row + 255 and columns col to col + 255,
// over the steps k0 to k1 - 1 along k. Tiles 0 to F - 1 go round robin over the clusters (cluster c takes
// c, c + clusters, ...). If the S tiles left over fill at most half a round, each is cut into two pieces
// along k, for clusters 2j and 2j + 1: piece 0 takes the first SPLIT / 16 of the steps and stores its sums to C,
// and piece 1 takes the rest and adds its sums to C once piece 0's stores are done.
// Piece 0 is item 0 of cluster 2j, so its stores reach C early. Piece 1 is item 1 of cluster 2j + 1, after one
// whole tile, so it does not wait for piece 0, and the cluster's last write-out is a plain store.
// With the pieces first the split can be even, which gives the busiest cluster the fewest steps
#ifndef SPLIT
#define SPLIT 8
#endif
struct Work { int row, col, k0, k1, piece, split; };   // piece -1: a whole tile
// The host divides the tiles over the clusters once per launch, so get_work has no integer division
// by a run-time value. The copy thread calls it before its first copy and warps 0 to 3 before each write-out
struct Sched {
    int split;                     // tiles that are cut into two pieces
    int full_tiles;                // tiles that are computed whole
    int full_q, full_r;            // full_tiles / clusters and full_tiles % clusters
    int tiles_m;                   // rows of tiles
    float inv_tiles_n, inv_band;   // 1 / tiles_n and 1 / (group * tiles_n)
};
// x / d for 0 <= x < 2^20, with inv = 1 / d
__device__ __forceinline__ int div_by(int x, float inv){ return (int)(((float)x + 0.5f) * inv); }
// the number of items of a cluster
__device__ __forceinline__ int count_work(int cluster, const Sched& sc){
    return sc.full_q + (cluster < sc.full_r ? 1 : 0) + (cluster < 2 * sc.split ? 1 : 0);
}
__device__ __forceinline__ bool get_work(int i, int cluster, int num_clusters, int tiles_n, int num_k, int group, const Sched& sc, Work& w){
    int n_full = sc.full_q + (cluster < sc.full_r ? 1 : 0);
    int tile;
    w.k0 = 0; w.k1 = num_k; w.piece = -1; w.split = 0;
    bool has_piece = cluster < 2 * sc.split;
    int pos = (has_piece && cluster % 2 == 1) ? min(1, n_full) : 0;   // the item that is the piece
    int j = (has_piece && i >= pos) ? i - 1 : i;                      // item i is whole tile j of the cluster
    if(has_piece && i == pos){
        w.split = cluster / 2; w.piece = cluster % 2;
        tile = sc.full_tiles + w.split;
        int mid = max(1, num_k * SPLIT / 16);
        if(w.piece == 0) w.k1 = mid; else w.k0 = mid;
    }
    else if(j >= 0 && j < n_full) tile = cluster + j * num_clusters;
    else return false;
    // tile order: row by row (group 0), or bands of group rows of tiles, column by column, so that the tiles
    // that run at the same time share their rows of A and columns of B in L2
    int tr, tc;
    if(group == 0){ tr = div_by(tile, sc.inv_tiles_n); tc = tile - tr * tiles_n; }
    else {
        int band = div_by(tile, sc.inv_band), in = tile - band * group * tiles_n;
        int rows = min(group, sc.tiles_m - band * group);
        tc = div_by(in, 1.0f / (float)rows); tr = band * group + in - tc * rows;
    }
    w.row = tr * 256;
    w.col = tc * 256;
    return true;
}

__device__ __forceinline__ uint32_t load_acquire(const unsigned int* p){
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void store_release(unsigned int* p, uint32_t v){
    asm volatile("st.release.gpu.global.u32 [%0], %1;\n" :: "l"(p), "r"(v) : "memory");
}

// when all tcgen05.mma that this thread issued so far are done, the barrier at this offset gets one arrival in both blocks
__device__ __forceinline__ void umma_commit_both(uint32_t bar){
    asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;\n"
                 :: "r"(bar), "h"((uint16_t)0b11) : "memory");
}

// 32 columns of 32-bit numbers from tensor memory: lane i of the warp gets row (lane of taddr) + i
__device__ __forceinline__ void tmem_load_32(uint32_t taddr, float v[32]){
    uint32_t r[32];
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 "
                 "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
                 "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
                   "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]),
                   "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]),
                   "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
                 : "r"(taddr));
    asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
    for(int i = 0; i < 32; i++) v[i] = __uint_as_float(r[i]);
}

// one block per SM, two blocks per cluster. Cluster c computes the 256 x 256 tiles c, c + clusters, c + 2 * clusters, ... of C
__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(NT) bf16gemm_22(const __grid_constant__ CUtensorMap map_A, const __grid_constant__ CUtensorMap map_B,
                                                 const __grid_constant__ CUtensorMap map_C, int M, int K, int N,
                                                 unsigned int* flags, int group, const Sched sc){
    extern __shared__ uint8_t smem_raw[];
    // the same offsets in both blocks. Only block 0's full and tmem_empty are used
    __shared__ __align__(8) uint64_t full[STAGES];    // full[s]: the tiles of buffer s have arrived in both blocks
    __shared__ __align__(8) uint64_t empty[STAGES];   // empty[s]: the tensor cores are done reading buffer s
    __shared__ __align__(8) uint64_t tmem_full[2];    // tmem_full[a]: the sums in set a are done
    __shared__ __align__(8) uint64_t tmem_empty[2];   // tmem_empty[a]: warps 0 to 3 of both blocks have read set a
    __shared__ uint32_t tmem_base;

    uint32_t smem = ((uint32_t)__cvta_generic_to_shared(smem_raw) + 1023) & ~1023u;
    auto tile_A = [&](int s){ return smem + s * STAGE_BYTES; };
    auto tile_B = [&](int s){ return smem + s * STAGE_BYTES + A_BYTES; };
    auto addr = [&](uint64_t* p){ return (uint32_t)__cvta_generic_to_shared(p); };

    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    uint32_t rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(rank));
    int cluster = blockIdx.x / 2, num_clusters = gridDim.x / 2;
    int num_k = (K + BK - 1) / BK;
    int tiles_n = (N + BN - 1) / BN;
    int n_items = count_work(cluster, sc);

    if(threadIdx.x == 0){
        for(int s = 0; s < STAGES; s++){
            mbar_init(addr(&full[s]), 2);    // one arrive.expect_tx from the TMA thread of each block
            mbar_init(addr(&empty[s]), 1);
        }
        for(int a = 0; a < 2; a++){
            mbar_init(addr(&tmem_full[a]), 1);
            mbar_init(addr(&tmem_empty[a]), 8);   // one arrival from each of warps 0 to 3 of both blocks
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    // The only cluster barrier of the kernel. After it both blocks have started and their barriers exist,
    // which the allocation below and every arrival on the other block's barriers need
    cluster_sync();
    // The MMA warp of each block allocates TMEM_COLS columns of its tensor memory for two sets of 128 x BN sums.
    // The other warps do not wait for it. The copy thread needs no tensor memory, and warps 0 to 3 first
    // touch it after a product, which the MMA warp of block 0 issues after its own allocation
    if(warp == MMA_WARP){
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;\n"
                     :: "r"((uint32_t)__cvta_generic_to_shared(&tmem_base)), "r"(TMEM_COLS));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;\n");
    }
    static_assert(TMEM_COLS == 512, "the whole tensor memory is allocated, so it starts at column 0");
    uint32_t tmem_d = 0;

    // it counts the tiles of A and B over all tiles of C: tile it goes into buffer it % STAGES,
    // and it is that buffer's (it / STAGES)-th use, so its barriers finish phase (it / STAGES) & 1
    if(warp == TMA_WARP){
        if(lane == 0){
            int it = 0;
            Work w;
            for(int i = 0; get_work(i, cluster, num_clusters, tiles_n, num_k, group, sc, w); i++){
                int block_row = w.row + rank * BM, b_col = w.col + rank * BN_HALF;
                for(int kt = w.k0; kt < w.k1; kt++, it++){
                    int s = it % STAGES;
                    // wait until the tensor cores are done with the tile that used buffer s before
                    if(it >= STAGES) mbar_wait(addr(&empty[s]), ((it / STAGES) - 1) & 1);
                    mbar_arrive_expect_tx_block0(addr(&full[s]), STAGE_BYTES);
                    tma_load_2d(tile_A(s), &map_A, kt * BK, block_row, addr(&full[s]));
                    for(int h = 0; h < BN_HALF / BOX_N; h++)
                        tma_load_2d(tile_B(s) + h * BK * BOX_N * 2, &map_B, b_col + h * BOX_N, kt * BK, addr(&full[s]));
                }
            }
        }
    } else if(warp == MMA_WARP){
        if(rank == 0 && lane == 0){
            // this loop issues the products for both SMs and must keep up with the tensor cores (4 products of
            // 256 x 256 x 16 take about 512 cycles), so it keeps a running buffer index and parity instead of
            // dividing by STAGES, and it adds offsets to two descriptors made once
            int t = 0, s = 0;
            uint32_t phase = 0;
            uint32_t full0 = addr(&full[0]), empty0 = addr(&empty[0]);
            uint64_t da0 = smem_desc(tile_A(0), 16, 1024), db0 = smem_desc(tile_B(0), BK * 128, 1024);
            Work w;
            uint32_t idesc = IDESC | ((uint32_t)(BN >> 3) << 17);
            for(; get_work(t, cluster, num_clusters, tiles_n, num_k, group, sc, w); t++){
                // set a is used by tiles a, a + 2, a + 4, ... of this cluster, so tile t is its (t / 2)-th use.
                // wait until warps 0 to 3 of both blocks have read the tile two before out of set a
                int a = t % 2, u = t / 2;
                uint32_t tmem_a = tmem_d + a * BN;
                if(u >= 1){
                    mbar_wait(addr(&tmem_empty[a]), (u - 1) & 1);
                    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                }
                for(int kt = w.k0; kt < w.k1; kt++){
                    mbar_wait(full0 + 8 * s, phase);
                    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                    // 4 tcgen05.mma of 256 x BN x 16 each: the descriptors hold addresses / 16, so step kk of buffer s is
                    // (s * STAGE_BYTES + 32 kk) / 16 further for A and (s * STAGE_BYTES + 2048 kk) / 16 further for B
                    uint64_t off = (uint64_t)((s * STAGE_BYTES) >> 4);
                    #pragma unroll
                    for(int kk = 0; kk < BK / 16; kk++)
                        umma(tmem_a, da0 + off + 2 * kk, db0 + off + 128 * kk, idesc, (kt > w.k0 || kk > 0) ? 1u : 0u);
                    umma_commit_both(empty0 + 8 * s);
                    if(++s == STAGES){ s = 0; phase ^= 1; }
                }
                // tmem_full[a] of both blocks gets its arrival when all the products of this tile are done
                umma_commit_both(addr(&tmem_full[a]));
            }
        }
    } else {
        // this warp's two buffers of 32 rows x 128 bytes. Lane i writes row i
        uint32_t buf_off = (smem - (uint32_t)__cvta_generic_to_shared(smem_raw)) + STAGES * STAGE_BYTES + 2 * warp * C_BYTES;
        uint8_t* my_row = smem_raw + buf_off + lane * 128;
        uint64_t evict_first = l2_evict_first();
        // A tile with at most 16 steps is done before its write-out, so the write-out sets the pace. The warp then
        // fills one buffer while TMA reads the other. With more steps the faster stores slow the copies of A and B
        const bool two = num_k <= 16;
        int t = 0;
        Work w;
        for(; get_work(t, cluster, num_clusters, tiles_n, num_k, group, sc, w); t++){
            int block_row = w.row + rank * BM, block_col = w.col;
            int a = t % 2, u = t / 2;
            mbar_wait(addr(&tmem_full[a]), u & 1);
            __syncwarp();
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
            unsigned int* flag = flags + (w.split * 2 + rank) * 4 + warp;
            // piece 1 adds to C only after the same warp of piece 0 (the same 32 rows) has stored its sums there
            if(w.piece == 1){
                if(lane == 0){
                    while(load_acquire(flag) == 0) {}
                    *flag = 0;   // ready for the next launch
                    asm volatile("fence.proxy.async;\n" ::: "memory");
                }
                __syncwarp();
            }
            bool last = t + 1 == n_items;     // the cluster's last item
            bool reused = t + 2 < n_items;    // a later item uses set a again
            for(int c0 = 0; c0 < BN; c0 += 32){
                float v[32];
                tmem_load_32(tmem_d + a * BN + ((uint32_t)(warp * 32) << 16) + c0, v);
                // after the last load the tensor cores may start the tile two after this one in set a.
                // Without such a tile nothing is sent, so a block needs nothing of the other block at its end
                if(c0 + 32 == BN && reused){
                    asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
                    if(lane == 0) mbar_arrive_block0(addr(&tmem_empty[a]));
                }
                int b = two ? (c0 / 32) % 2 : 0;
                uint32_t src = smem + STAGES * STAGE_BYTES + (2 * warp + b) * C_BYTES;
                uint8_t* row = my_row + b * C_BYTES;
                if(last){
                    // the buffers of A and B are free after the last product, so each box gets 4 KB of its own
                    // there and the warp does not wait for TMA between boxes
                    uint32_t off = warp * 8 * C_BYTES + (c0 / 32) * C_BYTES;
                    src = smem + off;
                    row = smem_raw + (smem - (uint32_t)__cvta_generic_to_shared(smem_raw)) + off + lane * 128;
                } else if(lane == 0){
                    // the buffer is free once TMA has read the box that was in it
                    if(two) tma_store_wait_but_one(); else tma_store_wait();
                }
                __syncwarp();
                // 8 chunks of 16 bytes, in the order of the 128-byte swizzle: chunk i of row r is at i ^ (r % 8).
                // TMA undoes the swizzle on the way to C
                for(int i = 0; i < 8; i++)
                    *reinterpret_cast<float4*>(row + ((i ^ (lane & 7)) << 4)) = make_float4(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]);
                // make the warp's writes visible to TMA, then lane 0 sends the 32 x 32 box to C.
                // TMA drops the part of a box that lies outside C
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                __syncwarp();
                if(lane == 0){
                    if(w.piece == 1) tma_reduce_add_2d(&map_C, block_col + c0, block_row + warp * 32, src, evict_first);
                    else tma_store_2d(&map_C, block_col + c0, block_row + warp * 32, src, evict_first);
                }
            }
            // piece 0: once its stores are in global memory, tell piece 1
            if(w.piece == 0 && lane == 0){
                tma_store_wait_done();
                asm volatile("fence.proxy.async;\n" ::: "memory");
                store_release(flag, 1);
            }
        }
        // the buffer must stay until TMA has read the last box
        if(lane == 0) tma_store_wait();
    }

    // a block frees its tensor memory when its own warps are done with it. It does not wait for the other block
    asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
    __syncthreads();
    if(warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n" :: "r"(tmem_d), "r"(TMEM_COLS));
}

// a tensor map for TMA: a rows x cols row-major matrix of BF16 or FP32 numbers, copied in boxes of box_rows x box_cols
static CUtensorMap make_map(const void* X, CUtensorMapDataType type, int rows, int cols, int box_rows, int box_cols){
    int elem_bytes = type == CU_TENSOR_MAP_DATA_TYPE_FLOAT32 ? 4 : 2;
    using encode_fn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                   const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                   CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
    static encode_fn encode = nullptr;
    if(!encode){
        cudaDriverEntryPointQueryResult q;
        CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&encode, 12000, cudaEnableDefault, &q));
    }
    int row_bytes = box_cols * elem_bytes;
    CUtensorMapSwizzle swizzle = row_bytes == 32 ? CU_TENSOR_MAP_SWIZZLE_32B
                               : row_bytes == 64 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B;
    cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
    cuuint64_t strides[1] = {(cuuint64_t)cols * elem_bytes};
    cuuint32_t box[2] = {(cuuint32_t)box_cols, (cuuint32_t)box_rows};
    cuuint32_t elem_strides[2] = {1, 1};
    CUtensorMap map;
    CUresult res = encode(&map, type, 2, (void*)X, dims, strides, box, elem_strides,
                          CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if(res != CUDA_SUCCESS){ printf("cuTensorMapEncodeTiled failed: %d\n", (int)res); exit(1); }
    return map;
}

#ifndef BF16GEMM_22_NO_MAIN
int main(){
    const int M = 4096;
    const int K = 4096;
    const int N = 4096;
    const double peak_tflops = cuda_utils::B200_BF16_TFLOPS;

    // TMA needs every row of A and B to start on a multiple of 16 bytes
    if(K % 8 != 0 || N % 8 != 0){ printf("K and N must be multiples of 8\n"); return 1; }

    size_t size_A = (size_t)M * K * sizeof(__nv_bfloat16);
    size_t size_B = (size_t)K * N * sizeof(__nv_bfloat16);
    size_t size_C = (size_t)M * N * sizeof(float);

    // random numbers in [0, 1], rounded to BF16. h_Af and h_Bf keep the rounded values as floats
    // for the spot check, so the check measures only the error of the sums
    float *h_Af = (float*)malloc((size_t)M * K * sizeof(float));
    float *h_Bf = (float*)malloc((size_t)K * N * sizeof(float));
    __nv_bfloat16 *h_A = (__nv_bfloat16*)malloc(size_A);
    __nv_bfloat16 *h_B = (__nv_bfloat16*)malloc(size_B);
    float *h_C = (float*)malloc(size_C);
    cuda_utils::init_matrix(h_Af, M, K);
    cuda_utils::init_matrix(h_Bf, K, N);
    for (size_t i = 0; i < (size_t)M * K; i++) { h_A[i] = __float2bfloat16(h_Af[i]); h_Af[i] = __bfloat162float(h_A[i]); }
    for (size_t i = 0; i < (size_t)K * N; i++) { h_B[i] = __float2bfloat16(h_Bf[i]); h_Bf[i] = __bfloat162float(h_B[i]); }

    __nv_bfloat16 *d_A, *d_B;
    float *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, size_A));
    CUDA_CHECK(cudaMalloc(&d_B, size_B));
    CUDA_CHECK(cudaMalloc(&d_C, size_C));
    // one flag for each warp of each split tile: at most one split tile for every 2 clusters
    // when A and B don't fit in L2 together with the traffic of C, order the tiles in bands of 8 rows of tiles
    int group = ((size_t)M * K + (size_t)K * N) * 2 > (size_t)96 * 1024 * 1024 ? 8 : 0;
    unsigned int* d_flags;
    CUDA_CHECK(cudaMalloc(&d_flags, 80 * 8 * sizeof(unsigned int)));
    CUDA_CHECK(cudaMemset(d_flags, 0, 80 * 8 * sizeof(unsigned int)));

    CUDA_CHECK(cudaMemcpy(d_A, h_A, size_A, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, size_B, cudaMemcpyHostToDevice));

    CUtensorMap map_A = make_map(d_A, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, M, K, BM, BK);
    CUtensorMap map_B = make_map(d_B, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, K, N, BK, BOX_N);
    CUtensorMap map_C = make_map(d_C, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, M, N, 32, 32);

    // one cluster of 2 blocks for each pair of SMs, or one for each 256 x 256 tile of C if there are fewer tiles
    int num_sms;
    CUDA_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, 0));
    int num_tiles = cuda_utils::ceil_div(M, 2 * BM) * cuda_utils::ceil_div(N, BN);
    int num_clusters = num_tiles < num_sms / 2 ? num_tiles : num_sms / 2;
    dim3 blockDim(NT, 1, 1);
    dim3 gridDim(2 * num_clusters, 1, 1);
    CUDA_CHECK(cudaFuncSetAttribute(bf16gemm_22, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES));

    // how the tiles divide over the clusters, for get_work
    int tiles_n = cuda_utils::ceil_div(N, BN), num_k = cuda_utils::ceil_div(K, BK);
    int left = num_tiles % num_clusters;
    if(num_tiles > (1 << 20)){ printf("too many tiles for div_by\n"); return 1; }
    Sched sched;
    sched.split = (left > 0 && 2 * left <= num_clusters && num_k >= 2) ? left : 0;
    sched.full_tiles = num_tiles - sched.split;
    sched.full_q = sched.full_tiles / num_clusters;
    sched.full_r = sched.full_tiles % num_clusters;
    sched.tiles_m = num_tiles / tiles_n;
    sched.inv_tiles_n = 1.0f / (float)tiles_n;
    sched.inv_band = group ? 1.0f / (float)(group * tiles_n) : 0.0f;

    // warmup: run for at least 0.5 s so the GPU clock reaches its maximum
    auto warmup_start = std::chrono::steady_clock::now();
    do {
        bf16gemm_22<<<gridDim, blockDim, SMEM_BYTES>>>(map_A, map_B, map_C, M, K, N, d_flags, group, sched);
        CUDA_CHECK(cudaDeviceSynchronize());
    } while(std::chrono::steady_clock::now() - warmup_start < std::chrono::milliseconds(500));
    CUDA_CHECK(cudaGetLastError());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    int num_iterations = 20;
    CUDA_CHECK(cudaEventRecord(start));

    for(int iter = 0; iter < num_iterations; iter++) {
        bf16gemm_22<<<gridDim, blockDim, SMEM_BYTES>>>(map_A, map_B, map_C, M, K, N, d_flags, group, sched);
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float total_ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
    float avg_ms = total_ms / num_iterations;

    double flops_total = 2.0 * M * N * K;
    double achieved_tflops = (flops_total / (avg_ms * 1e-3)) / 1e12;

    printf("average time: %f ms\n", avg_ms);
    printf("achieved compute: %f TFLOPS\n", achieved_tflops);
    printf("theoretical max compute: %.2f TFLOPS (dense BF16 tensor cores)\n", peak_tflops);
    printf("percent of peak: %.1f%%\n", 100.0 * achieved_tflops / peak_tflops);

    CUDA_CHECK(cudaMemcpy(h_C, d_C, size_C, cudaMemcpyDeviceToHost));

    int num_checks = 100;
    int num_wrong = 0;
    double max_rel_err = 0.0;
    for (int t = 0; t < num_checks; t++) {
        int i = rand() % M;
        int j = rand() % N;
        double ref = 0.0;
        for (int k = 0; k < K; k++) {
            ref += (double)h_Af[(size_t)i * K + k] * h_Bf[(size_t)k * N + j];
        }
        double rel_err = fabs(h_C[(size_t)i * N + j] - ref) / fabs(ref);
        if (rel_err > max_rel_err) max_rel_err = rel_err;
        if (rel_err > 1e-3) num_wrong++;
    }
    printf("spot check: %d of %d wrong, max relative error %.2e\n", num_wrong, num_checks, max_rel_err);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(d_flags));
    free(h_Af);
    free(h_Bf);
    free(h_A);
    free(h_B);
    free(h_C);

    return num_wrong != 0;
}
#endif
/*

$ nvcc -O3 -gencode arch=compute_100a,code=sm_100a cuda/bf16gemm_22.cu -o bf16gemm_22 && ./bf16gemm_22      (B200, CUDA 13.5)
average time: 0.094082 ms
spot check: 0 of 100 wrong, max relative error 1.21e-05

(same session, 3 runs of each file: kernel 22 0.0928 to 0.0941 ms, kernel 21 0.0968 to 0.0969 ms;
 5 rounds of 20 launches: kernel 22 0.0918 to 0.0933 ms, kernel 21 0.0958 to 0.0969 ms, cuBLAS 0.0953 to 0.0976 ms;
 4 s of launches in a row, 3 rounds: kernel 22 0.0964 to 0.1004 ms, kernel 21 0.0994 to 0.1030 ms, cuBLAS 0.1038 to 0.1042 ms;
 A and B all zero, where the clock is not limited: kernel 22 0.0710 ms (1,935 TFLOPS), kernel 21 0.0770 ms, cuBLAS 0.0779 ms;
 4096 x 1024 x 4096: kernel 22 0.0288 ms, kernel 21 0.0350 ms, cuBLAS 0.0274 ms;
 8192 cubed: kernel 22 0.75 to 0.76 ms, kernel 21 0.75 to 0.76 ms, cuBLAS 0.72 to 0.77 ms)

*/
