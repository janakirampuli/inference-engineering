#pragma once
// Probes of single parts of the machine. None of them computes a GEMM.
#include "k24.cuh"
#include "tmem_gen.h"

// a product whose slice of A stays in the collector, and a product that takes its slice of A from there
__device__ __forceinline__ void umma_fill(uint32_t tmem_d, uint64_t desc_a, uint64_t desc_b, uint32_t idesc, uint32_t accumulate) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %4, 0;\n"
                 " tcgen05.mma.cta_group::2.kind::f16.collector::a::fill [%0], %1, %2, %3, p;\n}\n" ::"r"(tmem_d),
                 "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(accumulate));
}
__device__ __forceinline__ void umma_last(uint32_t tmem_d, uint64_t desc_a, uint64_t desc_b, uint32_t idesc, uint32_t accumulate) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %4, 0;\n"
                 " tcgen05.mma.cta_group::2.kind::f16.collector::a::lastuse [%0], %1, %2, %3, p;\n}\n" ::"r"(tmem_d),
                 "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(accumulate));
}

// The tensor cores alone. One thread issues rounds x 16 products back to back, with nothing between them, on one
// tile of A and two tiles of B that the block fills itself (zeros, or random numbers in [0, 1)).
//   MODE 0: all products go to set 0, as in a step of one item
//   MODE 1: four products for set 0, then the same four slices of A with the other tile of B for set 1
//   MODE 2: the same products, but each slice of A is used twice in a row
//   MODE 3: as 2 with the collector: the first product of a pair keeps its slice of A, the second takes it from there
// A set starts from zero every 16 rounds, which is 256 products, as many as a tile of C gets.
// out per cluster: [0] cycles until all products were issued, [1] cycles until all were done
#define RATE_SMEM (3 * K24_UNIT + 2048)
template <int MODE>
__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(NT) mma_rate(uint32_t *out, int rounds, int random) {
    extern __shared__ uint8_t smem_raw[];
    __shared__ __align__(8) uint64_t done;
    __shared__ uint32_t tmem_base;
    uint32_t smem = ((uint32_t)__cvta_generic_to_shared(smem_raw) + 1023) & ~1023u;
    uint16_t *tiles = reinterpret_cast<uint16_t *>(smem_raw + (smem - (uint32_t)__cvta_generic_to_shared(smem_raw)));
    for (int i = threadIdx.x; i < 3 * K24_UNIT / 2; i += NT) {
        unsigned x = i * 2654435761u + blockIdx.x * 40503u + 12345u;
        x ^= x >> 16;
        x *= 0x7feb352d;
        x ^= x >> 15;
        x *= 0x846ca68b;
        x ^= x >> 16;
        __nv_bfloat16 v = __float2bfloat16(random ? x * 0x1p-32f : 0.f);
        tiles[i] = *reinterpret_cast<uint16_t *>(&v);
    }
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    uint32_t rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(rank));
    const uint32_t bar = (uint32_t)__cvta_generic_to_shared(&done);
    if (threadIdx.x == 0) {
        mbar_init(bar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    cluster_sync();
    if (warp == MMA_WARP) {
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;\n" ::"r"(
                         (uint32_t)__cvta_generic_to_shared(&tmem_base)),
                     "r"(TMEM_COLS));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;\n");
    }
    // both blocks have their tensor memory and their tiles before the first product
    cluster_sync();
    if (warp == MMA_WARP && rank == 0 && lane == 0) {
        const uint64_t da = smem_desc(smem, 16, 1024), dx = smem_desc(smem + K24_UNIT, BK * 128, 1024),
                       dy = smem_desc(smem + 2 * K24_UNIT, BK * 128, 1024);
        const uint32_t idesc = IDESC | ((uint32_t)(BN >> 3) << 17);
        const uint32_t t0 = clock32();
        for (int r = 0; r < rounds; r++) {
            const uint32_t acc = (r & 15) != 0;
            if (MODE == 0) {
                for (int q = 0; q < 4; q++) {
                    umma(0, da, dx, idesc, q ? 1u : acc);
                    umma(0, da + 2, dx + 128, idesc, 1u);
                    umma(0, da + 4, dx + 256, idesc, 1u);
                    umma(0, da + 6, dx + 384, idesc, 1u);
                }
            } else if (MODE == 1) {
                for (int q = 0; q < 2; q++) {
                    umma(0, da, dx, idesc, q ? 1u : acc);
                    umma(0, da + 2, dx + 128, idesc, 1u);
                    umma(0, da + 4, dx + 256, idesc, 1u);
                    umma(0, da + 6, dx + 384, idesc, 1u);
                    umma(BN, da, dy, idesc, q ? 1u : acc);
                    umma(BN, da + 2, dy + 128, idesc, 1u);
                    umma(BN, da + 4, dy + 256, idesc, 1u);
                    umma(BN, da + 6, dy + 384, idesc, 1u);
                }
            } else if (MODE == 2) {
                for (int q = 0; q < 2; q++) {
                    umma(0, da, dx, idesc, q ? 1u : acc);
                    umma(BN, da, dy, idesc, q ? 1u : acc);
                    umma(0, da + 2, dx + 128, idesc, 1u);
                    umma(BN, da + 2, dy + 128, idesc, 1u);
                    umma(0, da + 4, dx + 256, idesc, 1u);
                    umma(BN, da + 4, dy + 256, idesc, 1u);
                    umma(0, da + 6, dx + 384, idesc, 1u);
                    umma(BN, da + 6, dy + 384, idesc, 1u);
                }
            } else {
                for (int q = 0; q < 2; q++) {
                    umma_fill(0, da, dx, idesc, q ? 1u : acc);
                    umma_last(BN, da, dy, idesc, q ? 1u : acc);
                    umma_fill(0, da + 2, dx + 128, idesc, 1u);
                    umma_last(BN, da + 2, dy + 128, idesc, 1u);
                    umma_fill(0, da + 4, dx + 256, idesc, 1u);
                    umma_last(BN, da + 4, dy + 256, idesc, 1u);
                    umma_fill(0, da + 6, dx + 384, idesc, 1u);
                    umma_last(BN, da + 6, dy + 384, idesc, 1u);
                }
            }
        }
        const uint32_t t1 = clock32();
        umma_commit_both(bar);
        mbar_wait(bar, 0);
        const uint32_t t2 = clock32();
        uint32_t *o = out + (blockIdx.x / 2) * 4;
        o[0] = t1 - t0;
        o[1] = t2 - t0;
    }
    // block 1 stays until block 0 is through
    if (warp == MMA_WARP && rank == 1 && lane == 0)
        mbar_wait(bar, 0);
    asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
    __syncthreads();
    if (warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n" ::"r"(0), "r"(TMEM_COLS));
}

// How fast warps read one set of sums (256 columns x 128 rows in each block) out of tensor memory into registers.
//   MODE 0: warps 0 to 3, 8 loads of 32 columns each (the write-out of kernel 23)
//   MODE 1: warps 0 to 3, 4 loads of 64 columns      MODE 2: warps 0 to 3, 2 loads of 128 columns
//   MODE 3: warps 0 to 7, 1 load of 128 columns      MODE 4: warps 0 to 7, 4 loads of 32 columns
// out per block: [w] cycles of warp w for reps reads of its part
template <int MODE>
__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(320) tmem_read(uint32_t *out, int reps) {
    __shared__ uint32_t tmem_base;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    cluster_sync();
    if (warp == 9) {
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;\n" ::"r"(
                         (uint32_t)__cvta_generic_to_shared(&tmem_base)),
                     "r"(TMEM_COLS));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;\n");
    }
    cluster_sync();
    const int readers = MODE >= 3 ? 8 : 4;
    const uint32_t base = (uint32_t)((warp & 3) * 32) << 16;
    uint32_t x = 0, total = 0;
    for (int r = 0; r < reps; r++) {
        __syncthreads();
        if (warp < readers) {
            const uint32_t t0 = clock32();
            if (MODE == 0) {
                for (int c0 = 0; c0 < 256; c0 += 32) {
                    uint32_t v[32];
                    tmem_ld_32(base + c0, v);
                    x ^= v[0] ^ v[31];
                }
            } else if (MODE == 1) {
                for (int c0 = 0; c0 < 256; c0 += 64) {
                    uint32_t v[64];
                    tmem_ld_64(base + c0, v);
                    x ^= v[0] ^ v[63];
                }
            } else if (MODE == 2) {
                for (int c0 = 0; c0 < 256; c0 += 128) {
                    uint32_t v[128];
                    tmem_ld_128(base + c0, v);
                    x ^= v[0] ^ v[127];
                }
            } else if (MODE == 3) {
                uint32_t v[128];
                tmem_ld_128(base + (warp >> 2) * 128, v);
                x ^= v[0] ^ v[127];
            } else {
                for (int c0 = 0; c0 < 128; c0 += 32) {
                    uint32_t v[32];
                    tmem_ld_32(base + (warp >> 2) * 128 + c0, v);
                    x ^= v[0] ^ v[31];
                }
            }
            total += clock32() - t0;
        }
    }
    if (lane == 0 && warp < readers) {
        out[blockIdx.x * 16 + warp] = total;
        out[blockIdx.x * 16 + 8 + warp] = x;
    }
    asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
    __syncthreads();
    if (warp == 9)
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n" ::"r"(0), "r"(TMEM_COLS));
}

// What a look at a barrier costs one thread: n looks at a barrier whose phase 0 is complete.
//   MODE 0: mbar_wait, as the kernels do it      MODE 1: one try_wait, and mbar_wait only if that fails
//   MODE 2: one test_wait                        MODE 3: a plain load of the 64 bits of the barrier
//   MODE 4: nothing                              MODE 5: mbar_wait_sleep
// out per block: [0] cycles of the n looks, [1] a sum (so that nothing is dropped), [2..11] the 64 bits of a barrier
// of count 2: after init, after one arrival, after two (phase 0 complete), after three, after an arrival that
// expects 100 bytes
template <int MODE> __global__ void __launch_bounds__(NT) wait_cost(uint32_t *out, int n) {
    __shared__ __align__(8) uint64_t b, c;
    if (threadIdx.x)
        return;
    const uint32_t bar = (uint32_t)__cvta_generic_to_shared(&b), bar2 = (uint32_t)__cvta_generic_to_shared(&c);
    mbar_init(bar, 1);
    mbar_init(bar2, 2);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    uint32_t *o = out + blockIdx.x * 16;
    const volatile uint64_t *w = &c;
    uint64_t s0 = *w;
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar2) : "memory");
    uint64_t s1 = *w;
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar2) : "memory");
    uint64_t s2 = *w;
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar2) : "memory");
    uint64_t s3 = *w;
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar2), "r"(100) : "memory");
    uint64_t s4 = *w;
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
    uint32_t x = 0;
    const volatile uint64_t *wb = &b;
    const uint32_t t0 = clock32();
    for (int i = 0; i < n; i++) {
        if (MODE == 0)
            mbar_wait(bar, 0);
        else if (MODE == 1) {
            uint32_t ok;
            asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                         : "=r"(ok)
                         : "r"(bar), "r"(0)
                         : "memory");
            if (!ok)
                mbar_wait(bar, 0);
            x += ok;
        } else if (MODE == 2) {
            uint32_t ok;
            asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                         : "=r"(ok)
                         : "r"(bar), "r"(0)
                         : "memory");
            x += ok;
        } else if (MODE == 3)
            x += (uint32_t)(*wb >> 32);
        else if (MODE == 5)
            mbar_wait_sleep(bar, 0, 50000);
    }
    const uint32_t t1 = clock32();
    o[0] = t1 - t0;
    o[1] = x;
    const uint64_t s[5] = {s0, s1, s2, s3, s4};
    for (int i = 0; i < 5; i++) {
        o[2 + 2 * i] = (uint32_t)s[i];
        o[3 + 2 * i] = (uint32_t)(s[i] >> 32);
    }
}

// What sets the pace of the thread that issues the products. Lane 0 of warp 9 of block 0 runs n rounds of work
// on tiles of zeros, while warps 0 to others - 1 of both blocks wait for it in one of several ways. All other
// threads leave at once.
//   MODE 0: mbar_wait on a complete barrier, P products, a commit      (a step of kernel 23)
//   MODE 1: the same with mbar_wait_fast                               MODE 2: P products and a commit
//   MODE 3: P products                                                 MODE 4: 16 multiplications, each on the last
//   MODE 5: as 2, but the descriptors pass through a load from shared memory, so the compiler cannot keep them in
//           the registers that the whole warp shares
//   MODE 6: a look at a word of shared memory in place of the barrier, P products, a commit
//   MODE 7: mbar_wait, P products (no commit)                          MODE 8: P products, mbar_wait, a commit
//   MODE 9: a look at a word, P products (no commit)                   MODE 10: P - 1 products, mbar_wait, a product, a commit
//   how 0: the others spin in mbar_wait      1: they sleep in mbar_wait_sleep
//   how 2: all nine other warps wait at the block barrier
// out per cluster: [0] cycles of the n rounds, [1] cycles until all products were done
template <int MODE, int P>
__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(K24_NT) step_cost(uint32_t *out, int n, int others, int how) {
    extern __shared__ uint8_t smem_raw[];
    __shared__ __align__(8) uint64_t done, ready, sink, gate;
    __shared__ uint32_t tmem_base;
    __shared__ uint32_t zero_word;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    uint32_t smem = ((uint32_t)__cvta_generic_to_shared(smem_raw) + 1023) & ~1023u;
    uint32_t *tiles = reinterpret_cast<uint32_t *>(smem_raw + (smem - (uint32_t)__cvta_generic_to_shared(smem_raw)));
    uint32_t rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(rank));
    const uint32_t bar = (uint32_t)__cvta_generic_to_shared(&done), bar_ready = (uint32_t)__cvta_generic_to_shared(&ready),
                   bar_sink = (uint32_t)__cvta_generic_to_shared(&sink), bar_gate = (uint32_t)__cvta_generic_to_shared(&gate);
    if (warp == 9) {
        for (int i = lane; i < 2 * K24_UNIT / 4; i += 32)
            tiles[i] = 0;
        if (lane == 0) {
            zero_word = 0;
            mbar_init(bar, 1);
            mbar_init(bar_ready, 1);
            mbar_init(bar_sink, 1);
            mbar_init(bar_gate, 1);
            asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
            asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar_ready) : "memory"); // phase 0 of ready is complete
        }
        __syncwarp();
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;\n" ::"r"(
                         (uint32_t)__cvta_generic_to_shared(&tmem_base)),
                     "r"(TMEM_COLS));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;\n");
    }
    // both blocks have their barriers and their tensor memory. The cluster barrier needs every thread
    cluster_sync();
    if (how != 2 && warp != 9 && warp >= others)
        return;
    if (warp == 9 && rank == 0 && lane == 0) {
        uint64_t da = smem_desc(smem, 16, 1024), db = smem_desc(smem + K24_UNIT, BK * 128, 1024);
        const uint32_t idesc = IDESC | ((uint32_t)(BN >> 3) << 17);
        const volatile uint32_t *zw = &zero_word;
        uint32_t x = 12345;
        const uint32_t t0 = clock32();
        for (int i = 0; i < n; i++) {
            if (MODE == 0 || MODE == 7)
                mbar_wait(bar_ready, 0);
            if (MODE == 1)
                mbar_wait_fast(bar_ready, 0);
            if (MODE == 6 || MODE == 9)
                while (*zw != 0) {
                }
            if (MODE == 5) {
                da += *zw;
                db += *zw;
            }
            if (MODE == 4) {
#pragma unroll
                for (int g = 0; g < 16; g++)
                    x = x * 1664525u + 1013904223u;
            } else {
                if (MODE == 10 && P == 1)
                    mbar_wait(bar_ready, 0);
                umma(0, da, db, idesc, i > 0 ? 1u : 0u);
                if (MODE == 10 && P == 2)
                    mbar_wait(bar_ready, 0);
                if (P >= 2)
                    umma(0, da + 2, db + 128, idesc, 1u);
                if (P >= 4) {
                    umma(0, da + 4, db + 256, idesc, 1u);
                    if (MODE == 10)
                        mbar_wait(bar_ready, 0);
                    umma(0, da + 6, db + 384, idesc, 1u);
                }
                if (MODE == 8)
                    mbar_wait(bar_ready, 0);
                if (P >= 8) {
                    umma(BN, da, db, idesc, i > 0 ? 1u : 0u);
                    umma(BN, da + 2, db + 128, idesc, 1u);
                    umma(BN, da + 4, db + 256, idesc, 1u);
                    umma(BN, da + 6, db + 384, idesc, 1u);
                }
                if (MODE != 3 && MODE != 7 && MODE != 9)
                    umma_commit_both(bar_sink);
            }
        }
        const uint32_t t1 = clock32();
        umma_commit_both(bar);
        mbar_wait(bar, 0);
        const uint32_t t2 = clock32();
        uint32_t *o = out + (blockIdx.x / 2) * 4;
        o[0] = t1 - t0;
        o[1] = t2 - t0;
        o[2] = x;
        // lets the waiting warps of both blocks go
        umma_commit_both(bar_gate);
    }
    if (warp == 9) {
        // the other lanes, and block 1, stay until block 0 is through
        if (!(rank == 0 && lane == 0))
            mbar_wait(bar_gate, 0);
    } else if (how == 0)
        mbar_wait(bar_gate, 0);
    else if (how == 1)
        mbar_wait_sleep(bar_gate, 0, 50000);
    asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
    if (how == 2)
        __syncthreads(); // no thread has left in this case
    if (warp == 9)
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n" ::"r"(0), "r"(TMEM_COLS));
}
