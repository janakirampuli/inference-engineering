// Probe for kernel 26: measurements on a B200 that decide how the kernel writes its sums out and how it starts.
// It is not part of the kernel.
//
//   probe [parts]    runs the parts whose digits are given, e.g. probe 45. Without an argument: all parts
//
// Part 1, stores: a block stores 128 rows x 256 columns of FP32 (128 KB) from shared memory with TMA, in boxes of one
//   size. The cycles are counted until all stores are issued, until TMA has read all boxes, and until all of them are
//   in global memory. One block alone, and 148 blocks at once.
// Part 2, flags: the cycles of ld.acquire.gpu on a word in global memory and of fence.proxy.async, with nothing
//   waiting and after stores were issued.
// Part 3, launches: the time from launch to launch of a kernel that does next to nothing, with and without
//   clusters, with the shared memory and the threads of kernel 25 or with few, and what the first steps of kernel 25
//   add: the copy of the plan, the barrier of the cluster, and the tensor memory.
// Part 4, plain stores beside TMA stores: some of the 8 warps of a block store their 16 KB of the tile with st.global
//   from registers, the others with TMA. If the two kinds of stores do not share a limit, a block writes its sums
//   out faster with both.
// Part 5, launches of a kernel that runs for a set number of cycles: the time from the end of one launch to the start
//   of the next, which the host cannot hide here, and when the blocks of a launch start.
// Part 6, other ways to store 128 KB: TMA stores of 4 KB with other L2 policies or with none, and plain bulk copies
//   (cp.async.bulk without a tensor map) of 1 KB and of 4 KB of consecutive bytes.
// Part 7, what fence.proxy.async waits for: one thread keeps TMA busy with stores or with copies to shared memory, and
//   another thread issues a fence after a delay. The cycles until the fence returns are compared with the cycles
//   until the stores or copies are done.
// Part 8, copies to shared memory: how many bytes TMA brings to an SM in a cycle, by the size of a copy and by how
//   many copies are on their way at once. One block alone, and 148 blocks at once.
// Part 9, products: the cycles of tcgen05.mma for M = 128 by the width N, and whether the thread that issues the
//   products runs ahead of the tensor cores. Lane 0 alone, as in kernel 26, and one lane that elect.sync names.
#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "utils/cuda_utils.cuh"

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
__device__ __forceinline__ uint64_t l2_evict_first() {
    uint64_t policy;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
    return policy;
}
__device__ __forceinline__ void tma_store(const CUtensorMap *map, int x, int y, uint32_t src, uint64_t policy) {
    asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group.L2::cache_hint [%0, {%1, %2}], [%3], %4;\n" ::"l"(map), "r"(x),
                 "r"(y), "r"(src), "l"(policy)
                 : "memory");
    asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
}
__device__ __forceinline__ void tma_add(const CUtensorMap *map, int x, int y, uint32_t src, uint64_t policy) {
    asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.bulk_group.L2::cache_hint [%0, {%1, %2}], [%3], %4;\n" ::"l"(map),
                 "r"(x), "r"(y), "r"(src), "l"(policy)
                 : "memory");
    asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
}
__device__ __forceinline__ void store_wait_done() { asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory"); }
__device__ __forceinline__ void store_wait() { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
__device__ __forceinline__ uint32_t load_acquire(const unsigned int *p) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void store_release(unsigned int *p, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}

constexpr int TILE_BYTES = 128 * 256 * 4;
constexpr int STORE_SMEM = TILE_BYTES + 2048;

// ---- part 1
// Block b owns rows 128b to 128b + 127 of the scratch matrix (256 columns). Its boxes are numbered row of boxes by
// row of boxes. who 0: lane 0 of warp 0 issues all boxes. who 1: the boxes are dealt to the 8 warps in turn, and lane
// 0 of each warp issues its share, as the write-out warps of kernel 25 do. out: 4 clock values for each warp
__global__ void __launch_bounds__(256) store_probe(const __grid_constant__ CUtensorMap map, int box_rows, int box_cols, int who, int add,
                                                   uint32_t *out) {
    extern __shared__ uint8_t smem_raw[];
    const uint32_t smem0 = (uint32_t)__cvta_generic_to_shared(smem_raw);
    const uint32_t smem = (smem0 + 1023) & ~1023u;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    // zeros, so that the adds work on finite numbers
    for (int i = threadIdx.x; i < TILE_BYTES / 16; i += 256)
        *reinterpret_cast<float4 *>(smem_raw + (smem - smem0) + (size_t)i * 16) = make_float4(0, 0, 0, 0);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
    const int row0 = blockIdx.x * 128;
    const int nc = 256 / box_cols, n = (128 / box_rows) * nc;
    const uint32_t box_bytes = (uint32_t)box_rows * box_cols * 4;
    const int issuers = who ? min(8, n) : 1;
    const uint64_t policy = l2_evict_first();
    if (lane == 0 && warp < issuers) {
        const uint32_t t0 = clock32();
        for (int i = warp; i < n; i += issuers) {
            const int x = (i % nc) * box_cols, y = row0 + (i / nc) * box_rows;
            const uint32_t src = smem + (uint32_t)i * box_bytes;
            if (add) tma_add(&map, x, y, src, policy);
            else tma_store(&map, x, y, src, policy);
        }
        const uint32_t t1 = clock32();
        store_wait();
        const uint32_t t2 = clock32();
        store_wait_done();
        const uint32_t t3 = clock32();
        uint32_t *o = out + ((size_t)blockIdx.x * 8 + warp) * 4;
        o[0] = t0, o[1] = t1, o[2] = t2, o[3] = t3;
    }
}

// ---- part 2
// Lane 0 of each of the 8 warps: 16 loads of its flag, a fence with nothing waiting, `pending` stores of 4 KB and a
// fence right after them, the wait for the stores, and a fence with the release of the flag. out: 6 counts of cycles
__global__ void __launch_bounds__(256) flag_probe(const __grid_constant__ CUtensorMap map, unsigned int *flags, int pending, uint32_t *out) {
    extern __shared__ uint8_t smem_raw[];
    const uint32_t smem0 = (uint32_t)__cvta_generic_to_shared(smem_raw);
    const uint32_t smem = (smem0 + 1023) & ~1023u;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    for (int i = threadIdx.x; i < TILE_BYTES / 16; i += 256)
        *reinterpret_cast<float4 *>(smem_raw + (smem - smem0) + (size_t)i * 16) = make_float4(0, 0, 0, 0);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
    if (lane) return;
    unsigned int *f = flags + warp; // every block reads the same 8 words, which lie in one line of L2
    const uint64_t policy = l2_evict_first();
    uint32_t acc = 0;
    const uint32_t t0 = clock32();
    for (int i = 0; i < 16; i++) acc += load_acquire(f);
    const uint32_t t1 = clock32();
    asm volatile("fence.proxy.async;\n" ::: "memory");
    const uint32_t t2 = clock32();
    for (int i = 0; i < pending; i++)
        tma_store(&map, 32 * (i % 4) + 128 * (warp >> 2), blockIdx.x * 128 + (warp & 3) * 32, smem + (uint32_t)(warp * 4 + i % 4) * 4096, policy);
    const uint32_t t3 = clock32();
    asm volatile("fence.proxy.async;\n" ::: "memory");
    const uint32_t t4 = clock32();
    store_wait_done();
    const uint32_t t5 = clock32();
    asm volatile("fence.proxy.async;\n" ::: "memory");
    store_release(f, acc | 1);
    const uint32_t t6 = clock32();
    uint32_t *o = out + ((size_t)blockIdx.x * 8 + warp) * 6;
    o[0] = t1 - t0, o[1] = t2 - t1, o[2] = t3 - t2, o[3] = t4 - t3, o[4] = t5 - t4, o[5] = t6 - t5;
}

// ---- part 3
// what, bit 0: every thread copies a word of a table in global memory to shared memory, as kernel 25 copies its plan.
// bit 1: a barrier of all threads (of the cluster, if the kernel has clusters). bit 2: the block takes all of its
// tensor memory and gives it back. out, for each block: timer at the start and at the end, and the cycles of the
// three steps
__device__ __forceinline__ void launch_body(const int what, const uint32_t *words, uint32_t *out, const bool cluster) {
    __shared__ uint32_t rec[320];
    __shared__ uint32_t tmem_base;
    const uint32_t t0 = timer32(), c0 = clock32();
    if (what & 1) rec[threadIdx.x] = words[(size_t)(cluster ? blockIdx.x / 2 : blockIdx.x) * 352 + 4 + threadIdx.x];
    const uint32_t c1 = clock32();
    if (what & 2) {
        if (cluster) {
            asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
            asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
        } else __syncthreads();
    }
    const uint32_t c2 = clock32();
    if (what & 4) {
        if (threadIdx.x < 32) {
            if (cluster) {
                asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;\n" ::"r"(
                                 (uint32_t)__cvta_generic_to_shared(&tmem_base)),
                             "r"(512));
                asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;\n");
            } else {
                asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n" ::"r"(
                                 (uint32_t)__cvta_generic_to_shared(&tmem_base)),
                             "r"(512));
                asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n");
            }
        }
        asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
        __syncthreads();
        if (threadIdx.x < 32) {
            if (cluster) asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n" ::"r"(0), "r"(512));
            else asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n" ::"r"(0), "r"(512));
        }
    }
    const uint32_t c3 = clock32();
    if (threadIdx.x == 0) {
        uint32_t *o = out + (size_t)blockIdx.x * 8;
        o[0] = t0, o[1] = timer32(), o[2] = c1 - c0, o[3] = c2 - c1, o[4] = c3 - c2, o[5] = rec[0] & 0, o[6] = 1;
    }
}
__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(320) launch_cluster(int what, const uint32_t *words, uint32_t *out) {
    launch_body(what, words, out, true);
}
__global__ void __launch_bounds__(320) launch_plain(int what, const uint32_t *words, uint32_t *out) { launch_body(what, words, out, false); }

// ---- part 4
// The warps below direct_warps store their part (32 rows x 128 columns) from registers: lane l holds row l, as after
// tcgen05.ld, and stores it in 32 instructions of 16 bytes. passes: how often they store it. The other warps issue
// their four boxes of 4 KB with TMA. out, for each warp: cycles until its stores are issued, and until they are done
// (TMA: in global memory. Plain stores: issued)
__global__ void __launch_bounds__(256) mix_probe(const __grid_constant__ CUtensorMap map, float *C, int direct_warps, int passes, uint32_t *out) {
    extern __shared__ uint8_t smem_raw[];
    const uint32_t smem0 = (uint32_t)__cvta_generic_to_shared(smem_raw);
    const uint32_t smem = (smem0 + 1023) & ~1023u;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    for (int i = threadIdx.x; i < TILE_BYTES / 16; i += 256)
        *reinterpret_cast<float4 *>(smem_raw + (smem - smem0) + (size_t)i * 16) = make_float4(1, 2, 3, 4);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
    const int r0 = (warp & 3) * 32, c0 = (warp >> 2) * 128;
    const int row = blockIdx.x * 128 + r0;
    const uint64_t policy = l2_evict_first();
    const uint32_t t0 = clock32();
    uint32_t t1 = 0, t2 = 0;
    if (warp < direct_warps) {
        float *p = C + (size_t)(row + lane) * 256 + c0;
        const float f = (float)lane;
        for (int k = 0; k < passes; k++) {
#pragma unroll
            for (int i = 0; i < 32; i++) *reinterpret_cast<float4 *>(p + 4 * i) = make_float4(f, f + (float)i, f + (float)k, 1.f);
        }
        t1 = t2 = clock32() - t0;
    } else if (lane == 0) {
        for (int b = 0; b < 4; b++) tma_store(&map, c0 + 32 * b, row, smem + (uint32_t)(warp * 4 + b) * 4096, policy);
        t1 = clock32() - t0;
        store_wait_done();
        t2 = clock32() - t0;
    }
    if (lane == 0) {
        uint32_t *o = out + ((size_t)blockIdx.x * 8 + warp) * 2;
        o[0] = t1, o[1] = t2;
    }
}

// ---- part b
// Plain stores of a block's tile of 128 x 256 sums (128 KB): each of 8 warps stores its 32 rows x 128 columns in 32
// instructions of 16 bytes for a lane.
// kind 0: lane l stores row l of the part, as a warp holds the sums after tcgen05.ld. An instruction then writes 16
//         bytes to each of 32 rows.
// kind 1: an instruction stores one row of the part and lane l its columns 4l to 4l + 3, so it writes 512 bytes in a row.
// kind 2: as kind 1, and every instruction first reads its 512 bytes from shared memory.
// kind 4: the kernel's TMA stores, 4 boxes of 4 KB for a warp.
// out, for each warp: cycles until its stores are issued, and (kind 4) until they are in global memory
__global__ void __launch_bounds__(256) plain_kinds(const __grid_constant__ CUtensorMap map, float *C, int kind, uint32_t *out) {
    extern __shared__ uint8_t smem_raw[];
    const uint32_t smem0 = (uint32_t)__cvta_generic_to_shared(smem_raw);
    const uint32_t smem = (smem0 + 1023) & ~1023u;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    for (int i = threadIdx.x; i < TILE_BYTES / 16; i += 256)
        *reinterpret_cast<float4 *>(smem_raw + (smem - smem0) + (size_t)i * 16) = make_float4(1, 2, 3, 4);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
    const int r0 = (warp & 3) * 32, c0 = (warp >> 2) * 128;
    const int row = blockIdx.x * 128 + r0;
    const float f = (float)lane;
    const uint32_t t0 = clock32();
    uint32_t t1 = 0, t2 = 0;
    if (kind == 0) {
        float *p = C + (size_t)(row + lane) * 256 + c0;
#pragma unroll
        for (int i = 0; i < 32; i++) *reinterpret_cast<float4 *>(p + 4 * i) = make_float4(f, f + (float)i, 2.f, 1.f);
        t1 = t2 = clock32() - t0;
    } else if (kind == 1) {
        float *p = C + (size_t)row * 256 + c0 + 4 * lane;
#pragma unroll
        for (int i = 0; i < 32; i++) *reinterpret_cast<float4 *>(p + (size_t)i * 256) = make_float4(f, f + (float)i, 2.f, 1.f);
        t1 = t2 = clock32() - t0;
    } else if (kind == 2) {
        float *p = C + (size_t)row * 256 + c0 + 4 * lane;
        const float4 *q = reinterpret_cast<const float4 *>(smem_raw + (smem - smem0) + (size_t)warp * 16384 + (size_t)lane * 16);
#pragma unroll
        for (int i = 0; i < 32; i++) *reinterpret_cast<float4 *>(p + (size_t)i * 256) = q[i * 32];
        t1 = t2 = clock32() - t0;
    } else if (lane == 0) {
        const uint64_t policy = l2_evict_first();
        for (int b = 0; b < 4; b++) tma_store(&map, c0 + 32 * b, row, smem + (uint32_t)(warp * 4 + b) * 4096, policy);
        t1 = clock32() - t0;
        store_wait_done();
        t2 = clock32() - t0;
    }
    if (lane == 0) {
        uint32_t *o = out + ((size_t)blockIdx.x * 8 + warp) * 2;
        o[0] = t1, o[1] = t2;
    }
}

// ---- part 6
// kind 0 to 3: 32 TMA stores of 4 KB with the policy evict_first, evict_normal, evict_last, or without a policy.
// kind 4, 5: bulk copies without a tensor map, 128 of 1 KB or 32 of 4 KB, to consecutive bytes of the block's part of
// the scratch matrix. Lane 0 of each of the 8 warps issues its share. out: 4 clock values for each warp, as in part 1
__global__ void __launch_bounds__(256) store_kinds(const __grid_constant__ CUtensorMap map, float *C, int kind, uint32_t *out) {
    extern __shared__ uint8_t smem_raw[];
    const uint32_t smem0 = (uint32_t)__cvta_generic_to_shared(smem_raw);
    const uint32_t smem = (smem0 + 1023) & ~1023u;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    for (int i = threadIdx.x; i < TILE_BYTES / 16; i += 256)
        *reinterpret_cast<float4 *>(smem_raw + (smem - smem0) + (size_t)i * 16) = make_float4(0, 0, 0, 0);
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncthreads();
    if (lane) return;
    const int row0 = blockIdx.x * 128;
    uint64_t policy = 0;
    if (kind == 0) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(policy));
    if (kind == 1) asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;\n" : "=l"(policy));
    if (kind == 2) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(policy));
    const uint32_t t0 = clock32();
    if (kind <= 3) {
        for (int i = warp; i < 32; i += 8) {
            const int x = (i % 8) * 32, y = row0 + (i / 8) * 32;
            const uint32_t src = smem + (uint32_t)i * 4096;
            if (kind == 3) {
                asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];\n" ::"l"(&map), "r"(x), "r"(y), "r"(src)
                             : "memory");
                asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
            } else tma_store(&map, x, y, src, policy);
        }
    } else {
        const uint32_t size = kind == 4 ? 1024 : 4096;
        const int n = TILE_BYTES / (int)size;
        char *base = reinterpret_cast<char *>(C) + (size_t)row0 * 256 * 4;
        for (int i = warp; i < n; i += 8) {
            asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;\n" ::"l"(base + (size_t)i * size), "r"(smem + (uint32_t)i * size),
                         "r"(size)
                         : "memory");
            asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
        }
    }
    const uint32_t t1 = clock32();
    store_wait();
    const uint32_t t2 = clock32();
    store_wait_done();
    const uint32_t t3 = clock32();
    uint32_t *o = out + ((size_t)blockIdx.x * 8 + warp) * 4;
    o[0] = t0, o[1] = t1, o[2] = t2, o[3] = t3;
}

// ---- part 7
// Lane 0 of warp 0 keeps TMA busy. stream 0: nothing. 1: 32 stores of 4 KB, all issued at once. 2: 12 copies of 16 KB
// from global to shared memory, all issued at once. 3: the same copies with at most 2 on their way, as the copy thread
// of the kernel keeps them. Lane 0 of warp 1 issues one fence `delay` cycles after the start. fence 0:
// fence.proxy.async. 1: fence.proxy.async.global. 2: fence.proxy.async.shared::cta. out, in cycles since the start: all
// issued, all done, the fence issued, the fence returned, and the cycles of the same fence run twice before the start
constexpr int FP_LOADS = 12, FP_LOAD_BYTES = 16384;
constexpr int FENCE_SMEM = FP_LOADS * FP_LOAD_BYTES + 2048;
__device__ __forceinline__ void fence_of(int kind) {
    if (kind == 0) asm volatile("fence.proxy.async;\n" ::: "memory");
#ifdef PROBE_FENCE_GLOBAL
    else if (kind == 1) asm volatile("fence.proxy.async.global;\n" ::: "memory");
#endif
    else if (kind == 2) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
__device__ __forceinline__ void bar_wait(uint32_t bar) {
    uint32_t done = 0;
    while (!done) {
        asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                     : "=r"(done)
                     : "r"(bar), "r"(0)
                     : "memory");
    }
}
__global__ void __launch_bounds__(64) fence_probe(const __grid_constant__ CUtensorMap map, const float *C, int stream, int fence, int delay,
                                                  uint32_t *out) {
    extern __shared__ uint8_t smem_raw[];
    __shared__ __align__(8) uint64_t bar[FP_LOADS];
    const uint32_t smem0 = (uint32_t)__cvta_generic_to_shared(smem_raw);
    const uint32_t smem = (smem0 + 1023) & ~1023u;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    for (int i = threadIdx.x; i < FP_LOADS * FP_LOAD_BYTES / 16; i += 64)
        *reinterpret_cast<float4 *>(smem_raw + (smem - smem0) + (size_t)i * 16) = make_float4(0, 0, 0, 0);
    if (threadIdx.x == 0) {
        for (int i = 0; i < FP_LOADS; i++)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"((uint32_t)__cvta_generic_to_shared(&bar[i])), "r"(1) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    uint32_t cold = 0, warm = 0;
    if (threadIdx.x == 32) {
        uint32_t c = clock32();
        fence_of(fence);
        cold = clock32() - c;
        c = clock32();
        fence_of(fence);
        warm = clock32() - c;
    }
    __syncthreads();
    if (lane) return;
    uint32_t *o = out + (size_t)blockIdx.x * 8;
    const uint32_t t0 = clock32();
    if (warp == 0) {
        uint32_t issued = 0, done = 0;
        if (stream == 1) {
            const uint64_t policy = l2_evict_first();
            for (int i = 0; i < 32; i++) tma_store(&map, (i % 8) * 32, blockIdx.x * 128 + (i / 8) * 32, smem + (uint32_t)i * 4096, policy);
            issued = clock32() - t0;
            store_wait_done();
            done = clock32() - t0;
        } else if (stream >= 2) {
            const char *base = reinterpret_cast<const char *>(C) + (size_t)blockIdx.x * TILE_BYTES;
            for (int i = 0; i < FP_LOADS; i++) {
                if (stream == 3 && i >= 2) bar_wait((uint32_t)__cvta_generic_to_shared(&bar[i - 2]));
                const uint32_t b = (uint32_t)__cvta_generic_to_shared(&bar[i]);
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(b), "r"(FP_LOAD_BYTES) : "memory");
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(
                                 smem + (uint32_t)i * FP_LOAD_BYTES),
                             "l"(base + (size_t)(i % 8) * FP_LOAD_BYTES), "r"(FP_LOAD_BYTES), "r"(b)
                             : "memory");
            }
            issued = clock32() - t0;
            for (int i = 0; i < FP_LOADS; i++) bar_wait((uint32_t)__cvta_generic_to_shared(&bar[i]));
            done = clock32() - t0;
        }
        o[0] = issued, o[1] = done;
    } else {
        while (clock32() - t0 < (uint32_t)delay) {
        }
        const uint32_t ti = clock32() - t0;
        fence_of(fence);
        const uint32_t tr = clock32() - t0;
        o[2] = ti, o[3] = tr, o[4] = cold, o[5] = warm;
    }
}

// ---- part 5
// Thread 0 runs for `cycles` cycles and the other threads leave at once. With alloc, warp 0 also takes the tensor
// memory at the start and gives it back at the end. out, for each block: the timer at its start and at its end
__device__ __forceinline__ void spin_body(const int cycles, const int alloc, uint32_t *out, const bool cluster) {
    __shared__ uint32_t tmem_base;
    const uint32_t t0 = timer32(), c0 = clock32();
    if (alloc && threadIdx.x < 32) {
        if (cluster) {
            asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;\n" ::"r"((uint32_t)__cvta_generic_to_shared(&tmem_base)),
                         "r"(512));
            asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;\n");
        } else {
            asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n" ::"r"((uint32_t)__cvta_generic_to_shared(&tmem_base)),
                         "r"(512));
            asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n");
        }
    }
    if (threadIdx.x == 0)
        while (clock32() - c0 < (uint32_t)cycles) {
        }
    if (alloc && threadIdx.x < 32) {
        __syncwarp();
        if (cluster) asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n" ::"r"(0), "r"(512));
        else asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n" ::"r"(0), "r"(512));
    }
    if (threadIdx.x == 0) {
        uint32_t *o = out + (size_t)blockIdx.x * 8;
        o[0] = t0, o[1] = timer32();
    }
}
__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(320) spin_cluster(int cycles, int alloc, uint32_t *out) {
    spin_body(cycles, alloc, out, true);
}
__global__ void __launch_bounds__(320) spin_plain(int cycles, int alloc, uint32_t *out) { spin_body(cycles, alloc, out, false); }
// the same kernel with as many bytes of arguments as kernel 26 has: five tensor maps, the first items and the rest
struct SpinPad {
    uint32_t w[1152];
};
__global__ void __launch_bounds__(320) spin_pad(const __grid_constant__ SpinPad pad, int cycles, int alloc, uint32_t *out) {
    spin_body(cycles + (int)(pad.w[blockIdx.x] & 0), alloc, out, false);
}

// ---- part j
// The first reads of the arguments of a kernel. Warp 8 of a block of 11 warps reads ten words of 4,608 bytes of
// arguments one after the other. All words are 0, and the index of each read is the word before it plus a constant,
// so a read starts when the one before it is done. Each read is followed by a store of the word to shared memory and
// a read of the clock: a warp issues its instructions in order, so the clock is read when the word is there.
// The words, as offsets in bytes: 0, 4 (the same 64 bytes), 256, 260, 1024, 2048, 4096, 4160 (64 on), 4176 (16 on),
// 4128 (32 after 4096).
// mode 0: the other warps leave at once. 1: each of warps 0 to 7 reads one of these words in its first instructions.
// 2: warp 8 first reads one word of each of the lines at once, in one test. 3: all ten reads go to word 0.
// 4: the other warps run a loop for 3,000 cycles. out: cycles since the entry of the thread after each read
constexpr int CONST_POINTS = 10;
__global__ void __launch_bounds__(352) const_probe(const __grid_constant__ SpinPad pad, int mode, uint32_t *out) {
    __shared__ uint32_t sink[64];
    const uint32_t c0 = clock32();
    const int warp = threadIdx.x / 32;
    const uint32_t *const w = pad.w;
    if (warp != 8) {
        if (mode == 1 && warp < 8) {
            const int at = warp == 0 ? 64 : warp == 1 ? 256 : warp == 2 ? 512 : warp == 3 ? 1024 : warp == 4 ? 1040 : warp == 5 ? 1032 : warp == 6 ? 0 : 1044;
            if ((int)w[at] < 0) return;
            sink[warp] = w[at];
        }
        if (mode == 4)
            while (clock32() - c0 < 3000u) {
            }
        return;
    }
    if (mode == 2) {
        const int all = (int)(w[0] | w[64] | w[256] | w[512] | w[1024] | w[1040] | w[1032]);
        if (all < 0) return;
    }
    const uint32_t sink0 = (uint32_t)__cvta_generic_to_shared(sink) + 4u * (threadIdx.x & 31) + 128;
    uint32_t t[CONST_POINTS];
    uint32_t v = 0;
    const int same = mode == 3;
#define CONST_READ(i, at)                                                                  \
    v = w[(same ? 0 : (at)) + v];                                                          \
    asm volatile("st.shared.u32 [%0], %1;\n" ::"r"(sink0), "r"(v) : "memory");            \
    t[i] = clock32() - c0;
    CONST_READ(0, 0)
    CONST_READ(1, 1)
    CONST_READ(2, 64)
    CONST_READ(3, 65)
    CONST_READ(4, 256)
    CONST_READ(5, 512)
    CONST_READ(6, 1024)
    CONST_READ(7, 1040)
    CONST_READ(8, 1044)
    CONST_READ(9, 1032)
#undef CONST_READ
    if ((threadIdx.x & 31) == 0)
        for (int i = 0; i < CONST_POINTS; i++) out[(size_t)blockIdx.x * 16 + i] = t[i];
}

// ---- part 8
// Copies from global to shared memory with TMA, as the copy thread of the kernel issues them: a box of 64 columns (128
// bytes, with the 128-byte swizzle) and `rows` rows of a BF16 matrix. Lane 0 of warp 0 keeps `depth` copies on their
// way: copy i goes to slot i % depth, after the copy before it in that slot has arrived. Block b reads the rows from
// 128b on (modulo row_mod), and its copies go along the columns. out: cycles from the first copy until all n are
// issued, and until all have arrived
constexpr int LOAD_SMEM = 224 * 1024 + 1024;
constexpr int LOAD_BARS = 32;
__device__ __forceinline__ void wait_parity(uint32_t bar, uint32_t parity) {
    uint32_t done = 0;
    while (!done) {
        asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                     : "=r"(done)
                     : "r"(bar), "r"(parity)
                     : "memory");
    }
}
// true in one lane of the warp. All lanes of the warp must run it
__device__ __forceinline__ bool elect_one() {
    uint32_t pred = 0;
    asm volatile("{\n .reg .b32 rx;\n .reg .pred px;\n elect.sync rx|px, %1;\n @px mov.s32 %0, 1;\n}\n" : "+r"(pred) : "r"(0xFFFFFFFF));
    return pred != 0;
}
__global__ void __launch_bounds__(64) load_probe(const __grid_constant__ CUtensorMap map, int rows, int depth, int n, int row_mod, int cols,
                                                 uint32_t *out) {
    extern __shared__ uint8_t smem_raw[];
    __shared__ __align__(8) uint64_t bars[LOAD_BARS];
    const uint32_t smem = ((uint32_t)__cvta_generic_to_shared(smem_raw) + 1023) & ~1023u;
    const uint32_t bars0 = (uint32_t)__cvta_generic_to_shared(bars);
    if (threadIdx.x < LOAD_BARS) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bars0 + 8 * threadIdx.x), "r"(1) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    __syncthreads();
    if (threadIdx.x != 0) return;
    const uint32_t bytes = (uint32_t)rows * 128;
    const int y = (int)((blockIdx.x * 128u) % (uint32_t)row_mod);
    uint32_t slot = 0, use = 0;
    int x = 0;
    const uint32_t t0 = clock32();
    for (int i = 0; i < n; i++) {
        const uint32_t b = bars0 + 8 * slot;
        if (use) wait_parity(b, (use - 1) & 1);
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(b), "r"(bytes) : "memory");
        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::"r"(
                         smem + slot * bytes),
                     "l"(&map), "r"(x), "r"(y), "r"(b)
                     : "memory");
        x += 64;
        if (x == cols) x = 0;
        if (++slot == (uint32_t)depth) slot = 0, use++;
    }
    const uint32_t t1 = clock32();
    for (int i = n > depth ? n - depth : 0; i < n; i++) wait_parity(bars0 + 8 * (uint32_t)(i % depth), (uint32_t)(i / depth) & 1);
    const uint32_t t2 = clock32();
    out[blockIdx.x * 8 + 0] = t1 - t0;
    out[blockIdx.x * 8 + 1] = t2 - t0;
}

// The same copies from `issuers` warps of the block at once: warp w keeps `depth` copies on their way in slots of its
// own and reads rows of its own. lean 0: lane 0 of the warp runs the loop. lean 1: all lanes run it, and the lane
// that elect.sync names issues the copy. out, for each warp: cycles until its n copies are issued, and until they
// have arrived
__global__ void __launch_bounds__(128) load_probe2(const __grid_constant__ CUtensorMap map, int rows, int depth, int n, int row_mod, int cols,
                                                  int issuers, int lean, uint32_t *out) {
    extern __shared__ uint8_t smem_raw[];
    __shared__ __align__(8) uint64_t bars[LOAD_BARS];
    const uint32_t smem = ((uint32_t)__cvta_generic_to_shared(smem_raw) + 1023) & ~1023u;
    const uint32_t bars0 = (uint32_t)__cvta_generic_to_shared(bars);
    if (threadIdx.x < LOAD_BARS) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bars0 + 8 * threadIdx.x), "r"(1) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    __syncthreads();
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (warp >= issuers || (!lean && lane != 0)) return;
    const uint32_t bytes = (uint32_t)rows * 128;
    const int y = (int)((blockIdx.x * 128u + (uint32_t)warp * 256u) % (uint32_t)row_mod);
    const uint32_t first = (uint32_t)(warp * depth);
    uint32_t slot = 0, use = 0;
    int x = 0;
    const uint32_t t0 = clock32();
    for (int i = 0; i < n; i++) {
        const uint32_t b = bars0 + 8 * (first + slot);
        if (use) wait_parity(b, (use - 1) & 1);
        if (!lean || elect_one()) {
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(b), "r"(bytes) : "memory");
            asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::"r"(
                             smem + (first + slot) * bytes),
                         "l"(&map), "r"(x), "r"(y), "r"(b)
                         : "memory");
        }
        x += 64;
        if (x == cols) x = 0;
        if (++slot == (uint32_t)depth) slot = 0, use++;
    }
    const uint32_t t1 = clock32();
    for (int i = n > depth ? n - depth : 0; i < n; i++) wait_parity(bars0 + 8 * (first + (uint32_t)(i % depth)), (uint32_t)(i / depth) & 1);
    const uint32_t t2 = clock32();
    if (lane == 0) {
        out[blockIdx.x * 8 + warp * 2 + 0] = t1 - t0;
        out[blockIdx.x * 8 + warp * 2 + 1] = t2 - t0;
    }
}

// ---- part c
// The cost of single instructions of the copy loop. Warp 8 of a block of 11 warps runs n of a kind back to back.
// others 0: the other warps of the block are gone. 1: they test a barrier in a loop until warp 8 is done, as the
// kernel's waits did. 2: they sleep in that wait (mbarrier.try_wait with a time limit, as cuBLAS and CUTLASS wait).
// lean 0: lane 0 of warp 8 runs alone. 1: all its lanes run, and the lane that elect.sync names arrives and copies.
// WHAT 0: nothing but the loop        1: mbarrier.try_wait on a complete barrier     2: mbarrier.arrive.expect_tx
//      3: elect.sync                  4: a TMA copy of rows * 128 bytes
//      5: arrive.expect_tx and a TMA copy to a barrier of its own      6: 5 after a try_wait on a complete barrier
//      7: mbarrier.test_wait on a complete barrier                     8: mbarrier.test_wait on a barrier that is not complete
// out: cycles for the n instructions, cycles until the copies have arrived, and the clock when warp 8 completes the
// barrier of the other warps and when warp 9 goes on after it
constexpr int COST_BARS = 40;
__device__ __forceinline__ void wait_sleep(uint32_t bar, uint32_t parity, uint32_t ns) {
    uint32_t done = 0;
    while (!done) {
        asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}\n"
                     : "=r"(done)
                     : "r"(bar), "r"(parity), "r"(ns)
                     : "memory");
    }
}
template <int WHAT>
__global__ void __launch_bounds__(352) cost_probe(const __grid_constant__ CUtensorMap map, int rows, int n, int cols, int row_mod, int others, int lean,
                                                  uint32_t *out) {
    extern __shared__ uint8_t smem_raw[];
    __shared__ __align__(8) uint64_t bars[COST_BARS];
    const uint32_t smem = ((uint32_t)__cvta_generic_to_shared(smem_raw) + 1023) & ~1023u;
    const uint32_t bars0 = (uint32_t)__cvta_generic_to_shared(bars);
    // Barrier 0: the other warps wait for it. 1: complete from the start. 2: takes arrivals and is never complete.
    // 3: all copies of WHAT 4. 8 and up: one for each copy of WHAT 5 and 6
    if (threadIdx.x < COST_BARS)
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bars0 + 8 * threadIdx.x), "r"(threadIdx.x == 2 ? 100000 : 1) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    __syncthreads();
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const uint32_t stop = bars0, ready = bars0 + 8, sink = bars0 + 16, all = bars0 + 24, own = bars0 + 64;
    if (warp != 8) {
        if (others == 1) wait_parity(stop, 0);
        if (others == 2) wait_sleep(stop, 0, 50000);
        if (warp == 9 && lane == 0) out[blockIdx.x * 8 + 4] = clock32();
        return;
    }
    if (!lean && lane != 0) return;
    const uint32_t bytes = (uint32_t)rows * 128;
    const int y = (int)((blockIdx.x * 128u) % (uint32_t)row_mod);
    const uint32_t slots = bytes >= 16384 ? 12 : 32;
    if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(ready) : "memory");
    uint32_t count = 0;
    int x = 0;
    if (WHAT == 4 && (!lean || elect_one()))
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(all), "r"((uint32_t)n * bytes) : "memory");
    const uint32_t t0 = clock32();
    for (int i = 0; i < n; i++) {
        if (WHAT == 1 || WHAT == 6) wait_parity(ready, 0);
        if (WHAT == 3) count += elect_one();
        // 9: one read of the clock in a turn. 10: four. 11: a mark as the kernel's trace keeps it (lane 0 reads the
        // clock and stores the cycles since t0 to global memory). 12: the store alone
        if (WHAT == 9) count += clock32();
        if (WHAT == 10) count += clock32(), count ^= clock32(), count += clock32(), count ^= clock32();
        if (WHAT == 11 && lane == 0) out[(size_t)blockIdx.x * 8 + 6] = clock32() - t0;
        if (WHAT == 12 && lane == 0) out[(size_t)blockIdx.x * 8 + 6] = count + (uint32_t)i;
        if (WHAT == 7 || WHAT == 8) {
            uint32_t done;
            asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                         : "=r"(done)
                         : "r"(WHAT == 7 ? ready : sink), "r"(0)
                         : "memory");
            count += done;
        }
        if (WHAT == 2 || (WHAT >= 4 && WHAT <= 6)) {
            if (!lean || elect_one()) {
                const uint32_t b = WHAT == 4 ? all : own + 8 * (uint32_t)i;
                if (WHAT == 2) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(sink), "r"(16) : "memory");
                if (WHAT == 5 || WHAT == 6) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(b), "r"(bytes) : "memory");
                if (WHAT >= 4)
                    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::"r"(
                                     smem + ((uint32_t)i % slots) * bytes),
                                 "l"(&map), "r"(x), "r"(y), "r"(b)
                                 : "memory");
            }
            x += 64;
            if (x == cols) x = 0;
        }
    }
    const uint32_t t1 = clock32();
    if (WHAT == 4) wait_parity(all, 0);
    if (WHAT == 5 || WHAT == 6)
        for (int i = 0; i < n; i++) wait_parity(own + 8 * (uint32_t)i, 0);
    const uint32_t t2 = clock32();
    if (lane == 0) {
        uint32_t *o = out + (size_t)blockIdx.x * 8;
        o[0] = t1 - t0, o[1] = t2 - t0, o[2] = count;
        o[3] = clock32();
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(stop) : "memory");
    }
}
// ---- part h
// What the first instructions of a block cost. Warp 8 of a block of 11 warps (the others leave at once) makes 32
// barriers, one for each lane, runs the fence, and one lane, which elect.sync names, issues four TMA copies of
// `rows` x 64 BF16. mode 1: lane 0 first asks TMA to prefetch the first box to L2. mode 2: the fence is left out.
// out: cycles since the entry of the thread at 12 points. Every point is one more read of the clock
constexpr int START_POINTS = 12;
__global__ void __launch_bounds__(352) start_probe(const __grid_constant__ CUtensorMap map, int rows, int cols, int row_mod, int mode, uint32_t *out) {
    extern __shared__ uint8_t smem_raw[];
    __shared__ __align__(8) uint64_t bars[32];
    const uint32_t c0 = clock32();
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (warp != 8) return;
    const uint32_t smem = ((uint32_t)__cvta_generic_to_shared(smem_raw) + 1023) & ~1023u;
    const uint32_t bars0 = (uint32_t)__cvta_generic_to_shared(bars);
    uint32_t t[START_POINTS];
    for (int i = 0; i < START_POINTS; i++) t[i] = c0;
    t[0] = clock32();
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bars0 + 8 * (uint32_t)lane), "r"(1) : "memory");
    t[1] = clock32();
    if (mode != 2) asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    t[2] = clock32();
    __syncwarp();
    t[3] = clock32();
    const uint32_t bytes = (uint32_t)rows * 128;
    const int y = (int)((blockIdx.x * 128u) % (uint32_t)row_mod);
    if (mode == 1 && lane == 0) asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];\n" ::"l"(&map), "r"(0), "r"(y) : "memory");
    t[4] = clock32();
    const bool e = elect_one();
    t[5] = clock32();
    if (e) {
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bars0), "r"(4 * bytes) : "memory");
        t[6] = clock32();
#pragma unroll
        for (int i = 0; i < 4; i++) {
            asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::"r"(
                             smem + (uint32_t)i * bytes),
                         "l"(&map), "r"((64 * i) % cols), "r"(y), "r"(bars0)
                         : "memory");
            t[7 + i] = clock32();
        }
    }
    wait_parity(bars0, 0);
    t[11] = clock32();
    uint32_t *o = out + (size_t)blockIdx.x * 16;
    if (lane == 0)
        for (int i : {0, 1, 2, 3, 4, 5, 11}) o[i] = t[i] - c0;
    if (e)
        for (int i = 6; i < 11; i++) o[i] = t[i] - c0;
}
// ---- part d
// What the 230 cycles of a TMA copy in part c are the cost of. Warp 8 of a block of 11 warps (the others are gone)
// issues PER copies of 1 KB in every turn of its loop, n turns, all to one barrier.
// MODE 0: all copies use one tensor map, and each copy reads the next 64 columns
//      1: the copies use two tensor maps of the same matrix in turn
//      2: all copies have the same operands (the same columns and the same place in shared memory)
//      3: copies of 128 bytes without a tensor map (cp.async.bulk)
// lean 0: lane 0 of the warp runs alone. 1: all lanes run, and the lane that elect.sync names issues the copies of a turn.
// out: cycles for the n turns, and until all copies have arrived
template <int PER, int MODE>
__global__ void __launch_bounds__(352) burst_probe(const __grid_constant__ CUtensorMap map, const __grid_constant__ CUtensorMap map2, const uint16_t *A,
                                                   int n, int cols, int row_mod, int lean, uint32_t *out) {
    extern __shared__ uint8_t smem_raw[];
    __shared__ __align__(8) uint64_t bars[4];
    const uint32_t smem = ((uint32_t)__cvta_generic_to_shared(smem_raw) + 1023) & ~1023u;
    const uint32_t bars0 = (uint32_t)__cvta_generic_to_shared(bars);
    if (threadIdx.x < 4) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bars0 + 8 * threadIdx.x), "r"(1) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    __syncthreads();
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (warp != 8 || (!lean && lane != 0)) return;
    const uint32_t bytes = MODE == 3 ? 128 : 1024;
    const int y = (int)((blockIdx.x * 128u) % (uint32_t)row_mod);
    if (!lean || elect_one()) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bars0), "r"((uint32_t)(n * PER) * bytes) : "memory");
    int x = 0;
    uint32_t slot = 0;
    const uint32_t t0 = clock32();
    for (int i = 0; i < n; i++) {
        if (!lean || elect_one()) {
#pragma unroll
            for (int j = 0; j < PER; j++) {
                const int xj = MODE == 2 ? 0 : (x + 64 * j) & (cols - 1);
                const uint32_t dst = smem + (MODE == 2 ? 0u : ((slot + (uint32_t)j) & 31u)) * 1024u;
                if (MODE == 3) {
                    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(dst),
                                 "l"(A + (size_t)y * (size_t)cols + (size_t)xj), "r"(128), "r"(bars0)
                                 : "memory");
                } else if (MODE == 1 && (j & 1)) {
                    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::"r"(dst),
                                 "l"(&map2), "r"(xj), "r"(y), "r"(bars0)
                                 : "memory");
                } else if (MODE == 1 && PER == 1 && (i & 1)) {
                    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::"r"(dst),
                                 "l"(&map2), "r"(xj), "r"(y), "r"(bars0)
                                 : "memory");
                } else {
                    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::"r"(dst),
                                 "l"(&map), "r"(xj), "r"(y), "r"(bars0)
                                 : "memory");
                }
            }
        }
        x = (x + 64 * PER) & (cols - 1);
        slot = (slot + PER) & 31u;
    }
    const uint32_t t1 = clock32();
    wait_parity(bars0, 0);
    const uint32_t t2 = clock32();
    if (lane == 0) {
        uint32_t *o = out + (size_t)blockIdx.x * 8;
        o[0] = t1 - t0, o[1] = t2 - t0;
    }
}

// ---- part 9
// tcgen05.mma of one block (cta_group::1) with M = 128, K = 16 and N = n: BF16 operands (zeros) and FP32 sums. The
// warp issues `count` products in groups of four, as the product thread of the kernel does for a step, then a commit
// to a barrier, and waits for it. lean 0: only lane 0 runs the loop. lean 1: all lanes run the loop, and one lane,
// which elect.sync names once for a group, issues the four products. out: cycles until all products are issued, and
// until all are done
constexpr int MMA_SMEM = 3 * 16384 + 1024;
__device__ __forceinline__ uint64_t desc_of(uint32_t addr, uint32_t lbo, uint32_t sbo) {
    return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16) | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32) | (1ull << 46) |
           (2ull << 61);
}
__device__ __forceinline__ void mma1(uint32_t tmem_d, uint64_t desc_a, uint64_t desc_b, uint32_t idesc, uint32_t accumulate) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %4, 0;\n"
                 " tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}\n" ::"r"(tmem_d),
                 "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(accumulate));
}
__device__ __forceinline__ void commit1(uint32_t bar) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n" ::"r"(bar) : "memory");
}
__global__ void __launch_bounds__(32) mma_probe(int n, int count, int lean, uint32_t *out, int m = 128) {
    extern __shared__ uint8_t smem_raw[];
    __shared__ __align__(8) uint64_t bar0;
    __shared__ uint32_t tmem_base;
    const uint32_t smem = ((uint32_t)__cvta_generic_to_shared(smem_raw) + 1023) & ~1023u;
    uint32_t *const z = (uint32_t *)smem_raw;
    for (int i = threadIdx.x; i < MMA_SMEM / 4; i += 32) z[i] = 0;
    const uint32_t b = (uint32_t)__cvta_generic_to_shared(&bar0);
    if (threadIdx.x == 0) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(b), "r"(1) : "memory");
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n" ::"r"((uint32_t)__cvta_generic_to_shared(&tmem_base)),
                 "r"(512));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
    const uint64_t da = desc_of(smem, 16, 1024), db = desc_of(smem + 16384, 16, 1024);
    const uint32_t idesc = (1u << 4) | (1u << 7) | (1u << 10) | ((uint32_t)(m >> 4) << 24) | ((uint32_t)(n >> 3) << 17);
    uint32_t t0 = 0, t1 = 0, t2 = 0;
    if (!lean) {
        if (threadIdx.x == 0) {
            t0 = clock32();
            for (int i = 0; i < count; i += 4) {
                mma1(0, da, db, idesc, i > 0 ? 1u : 0u);
                mma1(0, da + 2, db + 2, idesc, 1u);
                mma1(0, da + 4, db + 4, idesc, 1u);
                mma1(0, da + 6, db + 6, idesc, 1u);
            }
            t1 = clock32();
            commit1(b);
            wait_parity(b, 0);
            t2 = clock32();
        }
    } else {
        t0 = clock32();
        for (int i = 0; i < count; i += 4) {
            if (elect_one()) {
                mma1(0, da, db, idesc, i > 0 ? 1u : 0u);
                mma1(0, da + 2, db + 2, idesc, 1u);
                mma1(0, da + 4, db + 4, idesc, 1u);
                mma1(0, da + 6, db + 6, idesc, 1u);
            }
        }
        t1 = clock32();
        if (elect_one()) commit1(b);
        wait_parity(b, 0);
        t2 = clock32();
    }
    __syncwarp();
    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n" ::"r"(0), "r"(512));
    if (threadIdx.x == 0) {
        out[blockIdx.x * 8 + 0] = t1 - t0;
        out[blockIdx.x * 8 + 1] = t2 - t0;
    }
}

template <class T> static T *dalloc(size_t n) {
    T *p;
    CUDA_CHECK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
    CUDA_CHECK(cudaMemset(p, 0, std::max<size_t>(n, 1) * sizeof(T)));
    return p;
}
static double med(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0.0 : v[v.size() / 2];
}

template <int W> static void cost_run(const CUtensorMap &m, int blocks, int rows, int n, int cols, int row_mod, int others, int lean, uint32_t *out) {
    static bool once = false;
    if (!once) {
        CUDA_CHECK(cudaFuncSetAttribute(cost_probe<W>, cudaFuncAttributeMaxDynamicSharedMemorySize, LOAD_SMEM));
        once = true;
    }
    cost_probe<W><<<blocks, 352, LOAD_SMEM>>>(m, rows, n, cols, row_mod, others, lean, out);
}
static void cost_any(int what, const CUtensorMap &m, int blocks, int rows, int n, int cols, int row_mod, int others, int lean, uint32_t *out) {
    switch (what) {
    case 0: cost_run<0>(m, blocks, rows, n, cols, row_mod, others, lean, out); break;
    case 1: cost_run<1>(m, blocks, rows, n, cols, row_mod, others, lean, out); break;
    case 2: cost_run<2>(m, blocks, rows, n, cols, row_mod, others, lean, out); break;
    case 3: cost_run<3>(m, blocks, rows, n, cols, row_mod, others, lean, out); break;
    case 4: cost_run<4>(m, blocks, rows, n, cols, row_mod, others, lean, out); break;
    case 5: cost_run<5>(m, blocks, rows, n, cols, row_mod, others, lean, out); break;
    case 6: cost_run<6>(m, blocks, rows, n, cols, row_mod, others, lean, out); break;
    case 7: cost_run<7>(m, blocks, rows, n, cols, row_mod, others, lean, out); break;
    case 8: cost_run<8>(m, blocks, rows, n, cols, row_mod, others, lean, out); break;
    case 9: cost_run<9>(m, blocks, rows, n, cols, row_mod, others, lean, out); break;
    case 10: cost_run<10>(m, blocks, rows, n, cols, row_mod, others, lean, out); break;
    case 11: cost_run<11>(m, blocks, rows, n, cols, row_mod, others, lean, out); break;
    default: cost_run<12>(m, blocks, rows, n, cols, row_mod, others, lean, out); break;
    }
}

#define BURST_CASE(P, M)                                                                                                       \
    case (P) * 10 + (M): {                                                                                                      \
        static bool once = false;                                                                                               \
        if (!once) {                                                                                                            \
            CUDA_CHECK(cudaFuncSetAttribute(burst_probe<P, M>, cudaFuncAttributeMaxDynamicSharedMemorySize, LOAD_SMEM));       \
            once = true;                                                                                                        \
        }                                                                                                                       \
        burst_probe<P, M><<<blocks, 352, LOAD_SMEM>>>(m, m2, A, n, cols, row_mod, lean, out);                                    \
    } break;
static void burst_any(int per, int mode, const CUtensorMap &m, const CUtensorMap &m2, const uint16_t *A, int blocks, int n, int cols, int row_mod, int lean,
                      uint32_t *out) {
    switch (per * 10 + mode) {
        BURST_CASE(1, 0) BURST_CASE(2, 0) BURST_CASE(4, 0) BURST_CASE(8, 0)
        BURST_CASE(1, 1) BURST_CASE(2, 1) BURST_CASE(4, 1) BURST_CASE(8, 1)
        BURST_CASE(1, 2) BURST_CASE(2, 2) BURST_CASE(4, 2) BURST_CASE(8, 2)
        BURST_CASE(1, 3) BURST_CASE(2, 3) BURST_CASE(4, 3) BURST_CASE(8, 3)
    default: break;
    }
}

int main(int argc, char **argv) {
    const std::string parts = argc > 1 ? argv[1] : "1234567";
    auto part = [&](char c) { return parts.find(c) != std::string::npos; };
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    const int sms = prop.multiProcessorCount;
    printf("device: %s, %d SMs\n", prop.name, sms);
    CUDA_CHECK(cudaFuncSetAttribute(store_probe, cudaFuncAttributeMaxDynamicSharedMemorySize, STORE_SMEM));
    CUDA_CHECK(cudaFuncSetAttribute(flag_probe, cudaFuncAttributeMaxDynamicSharedMemorySize, STORE_SMEM));
    const int big_smem = 12 * 16384 + 8 * 4096 + 1024;
    CUDA_CHECK(cudaFuncSetAttribute(launch_cluster, cudaFuncAttributeMaxDynamicSharedMemorySize, big_smem));
    CUDA_CHECK(cudaFuncSetAttribute(launch_plain, cudaFuncAttributeMaxDynamicSharedMemorySize, big_smem));
    CUDA_CHECK(cudaFuncSetAttribute(mix_probe, cudaFuncAttributeMaxDynamicSharedMemorySize, STORE_SMEM));
    CUDA_CHECK(cudaFuncSetAttribute(store_kinds, cudaFuncAttributeMaxDynamicSharedMemorySize, STORE_SMEM));
    CUDA_CHECK(cudaFuncSetAttribute(fence_probe, cudaFuncAttributeMaxDynamicSharedMemorySize, FENCE_SMEM));
    CUDA_CHECK(cudaFuncSetAttribute(spin_cluster, cudaFuncAttributeMaxDynamicSharedMemorySize, big_smem));
    CUDA_CHECK(cudaFuncSetAttribute(spin_plain, cudaFuncAttributeMaxDynamicSharedMemorySize, big_smem));
    CUDA_CHECK(cudaFuncSetAttribute(spin_pad, cudaFuncAttributeMaxDynamicSharedMemorySize, big_smem));

    const size_t rows = (size_t)sms * 128, cols = 256;
    float *C = dalloc<float>(rows * cols);
    uint32_t *out = dalloc<uint32_t>((size_t)sms * 8 * 8);
    std::vector<uint32_t> h((size_t)sms * 8 * 8);

    // ---- part 1
    if (part('1')) {
    printf("\n== part 1: TMA stores of 128 KB from one block. Cycles from the first store, medians of 8 launches\n");
    printf("%-34s %7s | %8s %8s %8s | %8s %8s %8s\n", "boxes", "", "1 block:", "", "", "148 blks:", "", "");
    printf("%-34s %7s | %8s %8s %8s | %8s %8s %8s\n", "rows x cols, bytes, who issues", "kind", "issued", "read", "in C", "issued", "read", "in C");
    struct Cfg {
        int r, c, who, add;
    };
    const Cfg cfgs[] = {{32, 32, 1, 0},  {32, 32, 0, 0},  {64, 32, 1, 0},   {128, 32, 1, 0},  {128, 32, 0, 0},  {32, 64, 1, 0},
                        {32, 128, 1, 0}, {64, 128, 1, 0}, {128, 128, 1, 0}, {128, 256, 1, 0}, {8, 128, 1, 0},   {4, 256, 1, 0},
                        {32, 32, 1, 1},  {128, 32, 1, 1}, {32, 128, 1, 1},  {128, 256, 1, 1}};
    for (const Cfg &g : cfgs) {
        const int row_bytes = g.c * 4;
        const CUtensorMapSwizzle swizzle = row_bytes <= 128 ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE;
        cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows}, strides[1] = {(cuuint64_t)cols * 4};
        cuuint32_t box[2] = {(cuuint32_t)g.c, (cuuint32_t)g.r}, es[2] = {1, 1};
        CUtensorMap m;
        const CUresult r = cuTensorMapEncodeTiled(&m, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, C, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                                  swizzle, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        char label[80];
        const int n = (128 / g.r) * (256 / g.c);
        snprintf(label, sizeof label, "%3d x %3d, %6d B x %2d, %s", g.r, g.c, g.r * g.c * 4, n, g.who ? "8 warps" : "1 thread");
        if (r != CUDA_SUCCESS) {
            printf("%-34s no tensor map (%d)\n", label, (int)r);
            continue;
        }
        double res[2][3];
        for (int bi = 0; bi < 2; bi++) {
            const int blocks = bi ? sms : 1;
            std::vector<double> a[3];
            for (int rep = 0; rep < 14; rep++) {
                CUDA_CHECK(cudaMemset(out, 0, (size_t)sms * 8 * 8 * 4));
                store_probe<<<blocks, 256, STORE_SMEM>>>(m, g.r, g.c, g.who, g.add, out);
                CUDA_CHECK(cudaDeviceSynchronize());
                if (rep < 6) continue;
                CUDA_CHECK(cudaMemcpy(h.data(), out, (size_t)sms * 8 * 8 * 4, cudaMemcpyDeviceToHost));
                std::vector<double> x[3];
                for (int b = 0; b < blocks; b++) {
                    const int issuers = g.who ? std::min(8, n) : 1;
                    uint32_t start = h[(size_t)b * 32];
                    for (int w = 1; w < issuers; w++)
                        if ((int32_t)(h[((size_t)b * 8 + w) * 4] - start) < 0) start = h[((size_t)b * 8 + w) * 4];
                    for (int j = 0; j < 3; j++) {
                        int32_t top = 0;
                        for (int w = 0; w < issuers; w++) top = std::max(top, (int32_t)(h[((size_t)b * 8 + w) * 4 + 1 + j] - start));
                        x[j].push_back(top);
                    }
                }
                for (int j = 0; j < 3; j++) a[j].push_back(med(x[j]));
            }
            for (int j = 0; j < 3; j++) res[bi][j] = med(a[j]);
        }
        printf("%-34s %7s | %8.0f %8.0f %8.0f | %8.0f %8.0f %8.0f\n", label, g.add ? "add" : "store", res[0][0], res[0][1], res[0][2], res[1][0],
               res[1][1], res[1][2]);
        fflush(stdout);
    }
    }

    // ---- part 2
    if (part('2')) {
        printf("\n== part 2: cycles of the steps around a flag, lane 0 of 8 warps, medians\n");
        printf("%-22s %10s %10s %12s %12s %12s %12s\n", "blocks, stores before", "16 loads", "fence", "issue", "fence after", "wait done", "fence+release");
        cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows}, strides[1] = {(cuuint64_t)cols * 4};
        cuuint32_t box[2] = {32, 32}, es[2] = {1, 1};
        CUtensorMap m;
        CUDA_CHECK((cudaError_t)cuTensorMapEncodeTiled(&m, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, C, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                                       CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                                       CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
        unsigned int *flags = dalloc<unsigned int>(64);
        for (int blocks : {1, 8, sms})
            for (int pending : {0, 1, 4}) {
                std::vector<double> a[6];
                for (int rep = 0; rep < 14; rep++) {
                    flag_probe<<<blocks, 256, STORE_SMEM>>>(m, flags, pending, out);
                    CUDA_CHECK(cudaDeviceSynchronize());
                    if (rep < 6) continue;
                    CUDA_CHECK(cudaMemcpy(h.data(), out, (size_t)sms * 8 * 6 * 4, cudaMemcpyDeviceToHost));
                    for (int j = 0; j < 6; j++) {
                        std::vector<double> x;
                        for (int i = 0; i < blocks * 8; i++) x.push_back(h[(size_t)i * 6 + j]);
                        a[j].push_back(med(x));
                    }
                }
                printf("%4d blocks, %d stores %10.0f %10.0f %12.0f %12.0f %12.0f %12.0f\n", blocks, pending, med(a[0]), med(a[1]), med(a[2]), med(a[3]),
                       med(a[4]), med(a[5]));
                fflush(stdout);
            }
    }

    // ---- part 3
    if (part('3')) {
        printf("\n== part 3: a kernel that does next to nothing. us from launch to launch in a row of 20000, and on the timer of the device\n");
        printf("%-58s %8s %8s | %7s %7s | %7s %7s %7s\n", "kernel", "period", "host", "runs ns", "gap ns", "copy", "barrier", "tmem");
        uint32_t *words = dalloc<uint32_t>((size_t)sms * 352);
        const int L = 8;
        uint32_t *rec = dalloc<uint32_t>((size_t)sms * 8 * (L + 1));
        std::vector<uint32_t> v((size_t)sms * 8 * L);
        cudaEvent_t ea, eb;
        CUDA_CHECK(cudaEventCreate(&ea));
        CUDA_CHECK(cudaEventCreate(&eb));
        struct V {
            int cluster, blocks, threads, smem, what;
        };
        std::vector<V> vs;
        for (int cluster : {0, 1}) {
            vs.push_back({cluster, sms, 64, 0, 0});
            vs.push_back({cluster, sms, 320, 0, 0});
            vs.push_back({cluster, sms, 320, big_smem, 0});
            vs.push_back({cluster, sms, 320, big_smem, 1});
            vs.push_back({cluster, sms, 320, big_smem, 3});
            vs.push_back({cluster, sms, 320, big_smem, 7});
            vs.push_back({cluster, 2, 320, big_smem, 7});
            vs.push_back({cluster, 64, 320, big_smem, 7});
        }
        for (const V &x : vs) {
            uint32_t *scratch = rec + (size_t)sms * 8 * L;
            auto launch = [&](uint32_t *o) {
                if (x.cluster) launch_cluster<<<x.blocks, x.threads, x.smem>>>(x.what, words, o);
                else launch_plain<<<x.blocks, x.threads, x.smem>>>(x.what, words, o);
            };
            for (int i = 0; i < 4000; i++) launch(scratch);
            CUDA_CHECK(cudaDeviceSynchronize());
            const int count = 20000;
            CUDA_CHECK(cudaEventRecord(ea));
            const auto h0 = std::chrono::steady_clock::now();
            for (int i = 0; i < count; i++) launch(scratch);
            const double host_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - h0).count() / count;
            CUDA_CHECK(cudaEventRecord(eb));
            CUDA_CHECK(cudaEventSynchronize(eb));
            float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ea, eb));
            CUDA_CHECK(cudaMemset(rec, 0, (size_t)sms * 8 * (L + 1) * 4));
            for (int i = 0; i < 2000; i++) launch(scratch);
            for (int i = 0; i < L; i++) launch(rec + (size_t)sms * 8 * i);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(v.data(), rec, (size_t)sms * 8 * L * 4, cudaMemcpyDeviceToHost));
            std::vector<double> runs, gaps, cyc[3];
            uint32_t end_before = 0;
            for (int i = 0; i < L; i++) {
                const uint32_t *r = v.data() + (size_t)sms * 8 * i;
                const uint32_t t0 = r[0];
                int32_t first = 0, last = 0;
                for (int b = 0; b < x.blocks; b++) {
                    first = std::min(first, (int32_t)(r[(size_t)b * 8] - t0));
                    last = std::max(last, (int32_t)(r[(size_t)b * 8 + 1] - t0));
                    for (int j = 0; j < 3; j++) cyc[j].push_back(r[(size_t)b * 8 + 2 + j]);
                }
                runs.push_back(last - first);
                if (i) gaps.push_back((int32_t)(t0 + (uint32_t)first - end_before));
                end_before = t0 + (uint32_t)last;
            }
            char label[100];
            snprintf(label, sizeof label, "%s, %3d blocks, %3d threads, %6d B, %s%s%s", x.cluster ? "clusters of 2" : "no clusters  ", x.blocks, x.threads,
                     x.smem, x.what & 1 ? "copy " : "", x.what & 2 ? "barrier " : "", x.what & 4 ? "tmem" : "");
            printf("%-58s %8.3f %8.3f | %7.0f %7.0f | %7.0f %7.0f %7.0f\n", label, 1000.0 * ms / count, host_us, med(runs), med(gaps), med(cyc[0]),
                   med(cyc[1]), med(cyc[2]));
            fflush(stdout);
        }
    }
    // ---- part 4
    if (part('4')) {
        printf("\n== part 4: plain stores beside TMA stores, 16 KB for each warp of a block. Cycles from the first store, medians\n");
        printf("%-44s | %8s %8s %8s | %8s %8s %8s\n", "warps with plain stores, passes", "1 block:", "", "", "148 blks:", "", "");
        printf("%-44s | %8s %8s %8s | %8s %8s %8s\n", "", "plain", "TMA iss", "TMA done", "plain", "TMA iss", "TMA done");
        cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows}, strides[1] = {(cuuint64_t)cols * 4};
        cuuint32_t box[2] = {32, 32}, es[2] = {1, 1};
        CUtensorMap m;
        CUDA_CHECK((cudaError_t)cuTensorMapEncodeTiled(&m, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, C, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                                       CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                                       CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
        struct X {
            int direct, passes;
        };
        for (const X &x : {X{0, 1}, X{8, 1}, X{8, 2}, X{8, 4}, X{8, 8}, X{1, 1}, X{2, 1}, X{3, 1}, X{4, 1}, X{2, 2}, X{4, 4}}) {
            double res[2][3] = {{0, 0, 0}, {0, 0, 0}};
            for (int bi = 0; bi < 2; bi++) {
                const int blocks = bi ? sms : 1;
                std::vector<double> a[3];
                for (int rep = 0; rep < 14; rep++) {
                    CUDA_CHECK(cudaMemset(out, 0, (size_t)sms * 8 * 8 * 4));
                    mix_probe<<<blocks, 256, STORE_SMEM>>>(m, C, x.direct, x.passes, out);
                    CUDA_CHECK(cudaDeviceSynchronize());
                    if (rep < 6) continue;
                    CUDA_CHECK(cudaMemcpy(h.data(), out, (size_t)sms * 8 * 8 * 4, cudaMemcpyDeviceToHost));
                    std::vector<double> y[3];
                    for (int b = 0; b < blocks; b++) {
                        uint32_t top[3] = {0, 0, 0};
                        for (int w = 0; w < 8; w++) {
                            const uint32_t *o = h.data() + ((size_t)b * 8 + w) * 2;
                            if (w < x.direct) top[0] = std::max(top[0], o[1]);
                            else top[1] = std::max(top[1], o[0]), top[2] = std::max(top[2], o[1]);
                        }
                        for (int j = 0; j < 3; j++) y[j].push_back(top[j]);
                    }
                    for (int j = 0; j < 3; j++) a[j].push_back(med(y[j]));
                }
                for (int j = 0; j < 3; j++) res[bi][j] = med(a[j]);
            }
            char label[80];
            snprintf(label, sizeof label, "%d warps plain x %d (%3d KB), %d warps TMA (%3d KB)", x.direct, x.passes, 16 * x.direct * x.passes, 8 - x.direct,
                     16 * (8 - x.direct));
            printf("%-44s | %8.0f %8.0f %8.0f | %8.0f %8.0f %8.0f\n", label, res[0][0], res[0][1], res[0][2], res[1][0], res[1][1], res[1][2]);
            fflush(stdout);
        }
    }

    // ---- part 5
    if (part('5') || part('i')) {
        if (part('5')) printf("\n== part 5: a kernel whose thread 0 runs for 8000 cycles. us from launch to launch in a row of 20000, and on the timer of the device\n");
        else printf("\n== part i: the same kernel with 12 bytes and with 4,620 bytes of arguments. us from launch to launch in a row of 20000\n");
        printf("%-52s %8s %8s | %7s %7s | %s\n", "kernel", "period", "host", "runs ns", "gap ns", "start of blocks 0, 1/4, 1/2, 3/4, last (ns)");
        const int L = 8;
        uint32_t *rec = dalloc<uint32_t>((size_t)sms * 8 * (L + 1));
        std::vector<uint32_t> v((size_t)sms * 8 * L);
        cudaEvent_t ea, eb;
        CUDA_CHECK(cudaEventCreate(&ea));
        CUDA_CHECK(cudaEventCreate(&eb));
        struct V {
            int cluster, blocks, threads, smem, alloc, pad;
        };
        std::vector<V> vs;
        if (part('5'))
            for (int cluster : {0, 1}) {
                for (int blocks : {sms, 128, 64, 16, 2}) vs.push_back({cluster, blocks, 320, big_smem, 1, 0});
                vs.push_back({cluster, sms, 320, big_smem, 0, 0});
                vs.push_back({cluster, sms, 64, 0, 0, 0});
            }
        else
            for (int rep = 0; rep < 2; rep++)
                for (int pad : {0, 1}) vs.push_back({0, sms, 320, big_smem, 1, pad});
        static SpinPad pad_words;
        for (const V &x : vs) {
            uint32_t *scratch = rec + (size_t)sms * 8 * L;
            auto launch = [&](uint32_t *o) {
                if (x.pad) spin_pad<<<x.blocks, x.threads, x.smem>>>(pad_words, 8000, x.alloc, o);
                else if (x.cluster) spin_cluster<<<x.blocks, x.threads, x.smem>>>(8000, x.alloc, o);
                else spin_plain<<<x.blocks, x.threads, x.smem>>>(8000, x.alloc, o);
            };
            for (int i = 0; i < 2000; i++) launch(scratch);
            CUDA_CHECK(cudaDeviceSynchronize());
            const int count = 20000;
            CUDA_CHECK(cudaEventRecord(ea));
            const auto h0 = std::chrono::steady_clock::now();
            for (int i = 0; i < count; i++) launch(scratch);
            const double host_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - h0).count() / count;
            CUDA_CHECK(cudaEventRecord(eb));
            CUDA_CHECK(cudaEventSynchronize(eb));
            float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ea, eb));
            CUDA_CHECK(cudaMemset(rec, 0, (size_t)sms * 8 * (L + 1) * 4));
            for (int i = 0; i < 2000; i++) launch(scratch);
            for (int i = 0; i < L; i++) launch(rec + (size_t)sms * 8 * i);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(v.data(), rec, (size_t)sms * 8 * L * 4, cudaMemcpyDeviceToHost));
            std::vector<double> runs, gaps, at[5];
            uint32_t end_before = 0;
            for (int i = 0; i < L; i++) {
                const uint32_t *r = v.data() + (size_t)sms * 8 * i;
                const uint32_t t0 = r[0];
                int32_t first = 0, last = 0;
                for (int b = 0; b < x.blocks; b++) {
                    first = std::min(first, (int32_t)(r[(size_t)b * 8] - t0));
                    last = std::max(last, (int32_t)(r[(size_t)b * 8 + 1] - t0));
                }
                for (int j = 0; j < 5; j++) at[j].push_back((int32_t)(r[(size_t)((x.blocks - 1) * j / 4) * 8] - t0) - first);
                runs.push_back(last - first);
                if (i) gaps.push_back((int32_t)(t0 + (uint32_t)first - end_before));
                end_before = t0 + (uint32_t)last;
            }
            char label[100];
            snprintf(label, sizeof label, "%s, %3d blocks, %3d threads, %6d B%s%s", x.cluster ? "clusters of 2" : "no clusters  ", x.blocks, x.threads, x.smem,
                     x.alloc ? ", tmem" : "", x.pad ? ", pad" : "");
            printf("%-52s %8.3f %8.3f | %7.0f %7.0f | %5.0f %5.0f %5.0f %5.0f %5.0f\n", label, 1000.0 * ms / count, host_us, med(runs), med(gaps),
                   med(at[0]), med(at[1]), med(at[2]), med(at[3]), med(at[4]));
            fflush(stdout);
        }
    }
    // ---- part 6
    if (part('6')) {
        printf("\n== part 6: other ways to store 128 KB from one block, issued by 8 warps. Cycles from the first store, medians\n");
        printf("%-44s | %8s %8s %8s | %8s %8s %8s\n", "", "1 block:", "", "", "148 blks:", "", "");
        printf("%-44s | %8s %8s %8s | %8s %8s %8s\n", "kind", "issued", "read", "in C", "issued", "read", "in C");
        cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows}, strides[1] = {(cuuint64_t)cols * 4};
        cuuint32_t box[2] = {32, 32}, es[2] = {1, 1};
        CUtensorMap m;
        CUDA_CHECK((cudaError_t)cuTensorMapEncodeTiled(&m, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, C, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                                       CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                                       CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
        const char *names[] = {"TMA 4 KB x 32, evict_first", "TMA 4 KB x 32, evict_normal", "TMA 4 KB x 32, evict_last",
                               "TMA 4 KB x 32, no policy",   "bulk copy 1 KB x 128",        "bulk copy 4 KB x 32"};
        for (int kind = 0; kind < 6; kind++) {
            double res[2][3];
            for (int bi = 0; bi < 2; bi++) {
                const int blocks = bi ? sms : 1;
                std::vector<double> a[3];
                for (int rep = 0; rep < 14; rep++) {
                    CUDA_CHECK(cudaMemset(out, 0, (size_t)sms * 8 * 8 * 4));
                    store_kinds<<<blocks, 256, STORE_SMEM>>>(m, C, kind, out);
                    CUDA_CHECK(cudaDeviceSynchronize());
                    if (rep < 6) continue;
                    CUDA_CHECK(cudaMemcpy(h.data(), out, (size_t)sms * 8 * 8 * 4, cudaMemcpyDeviceToHost));
                    std::vector<double> x[3];
                    for (int b = 0; b < blocks; b++) {
                        uint32_t start = h[(size_t)b * 32];
                        for (int w = 1; w < 8; w++)
                            if ((int32_t)(h[((size_t)b * 8 + w) * 4] - start) < 0) start = h[((size_t)b * 8 + w) * 4];
                        for (int j = 0; j < 3; j++) {
                            int32_t top = 0;
                            for (int w = 0; w < 8; w++) top = std::max(top, (int32_t)(h[((size_t)b * 8 + w) * 4 + 1 + j] - start));
                            x[j].push_back(top);
                        }
                    }
                    for (int j = 0; j < 3; j++) a[j].push_back(med(x[j]));
                }
                for (int j = 0; j < 3; j++) res[bi][j] = med(a[j]);
            }
            printf("%-44s | %8.0f %8.0f %8.0f | %8.0f %8.0f %8.0f\n", names[kind], res[0][0], res[0][1], res[0][2], res[1][0], res[1][1], res[1][2]);
            fflush(stdout);
        }
    }
    // ---- part 7
    if (part('7')) {
        printf("\n== part 7: a fence beside TMA work of another thread of the block. Cycles since the start, medians\n");
        printf("%-10s %-22s %-30s %6s | %7s %7s | %7s %7s %7s | %6s %6s\n", "blocks", "TMA work", "fence", "delay", "issued", "done", "fence at",
               "returns", "takes", "first", "second");
        cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows}, strides[1] = {(cuuint64_t)cols * 4};
        cuuint32_t box[2] = {32, 32}, es[2] = {1, 1};
        CUtensorMap m;
        CUDA_CHECK((cudaError_t)cuTensorMapEncodeTiled(&m, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, C, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                                       CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                                       CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
        const char *streams[] = {"none", "32 stores of 4 KB", "12 copies of 16 KB", "12 copies, 2 at a time"};
        const char *fences[] = {"fence.proxy.async", "fence.proxy.async.global", "fence.proxy.async.shared::cta"};
        for (int blocks : {1, sms})
            for (int stream = 0; stream < 4; stream++)
                for (int fence = 0; fence < 3; fence++)
                    for (int delay : {300, 1500}) {
#ifndef PROBE_FENCE_GLOBAL
                        if (fence == 1) continue;
#endif
                        if (stream == 0 && delay != 300) continue;
                        std::vector<double> a[6];
                        for (int rep = 0; rep < 14; rep++) {
                            CUDA_CHECK(cudaMemset(out, 0, (size_t)sms * 8 * 8 * 4));
                            fence_probe<<<blocks, 64, FENCE_SMEM>>>(m, C, stream, fence, delay, out);
                            CUDA_CHECK(cudaDeviceSynchronize());
                            if (rep < 6) continue;
                            CUDA_CHECK(cudaMemcpy(h.data(), out, (size_t)sms * 8 * 8 * 4, cudaMemcpyDeviceToHost));
                            std::vector<double> x[6];
                            for (int b = 0; b < blocks; b++)
                                for (int j = 0; j < 6; j++) x[j].push_back(h[(size_t)b * 8 + j]);
                            for (int j = 0; j < 6; j++) a[j].push_back(med(x[j]));
                        }
                        printf("%-10d %-22s %-30s %6d | %7.0f %7.0f | %7.0f %7.0f %7.0f | %6.0f %6.0f\n", blocks, streams[stream], fences[fence], delay,
                               med(a[0]), med(a[1]), med(a[2]), med(a[3]), med(a[3]) - med(a[2]), med(a[4]), med(a[5]));
                        fflush(stdout);
                    }
    }
    // ---- part 8
    if (part('8')) {
        printf("\n== part 8: TMA copies of BF16 from global to shared memory, with `depth` copies on their way. Cycles for a copy\n");
        printf("   and bytes in a cycle, medians of the blocks and of 6 launches. The time on the way is depth x the cycles for a copy\n");
        printf("%-9s %5s %9s | %9s %8s %8s %8s | %9s %8s %8s %8s\n", "box", "depth", "on the", "1 block:", "", "", "", "148 blks:", "", "", "");
        printf("%-9s %5s %9s | %9s %8s %8s %8s | %9s %8s %8s %8s\n", "bytes", "", "way, KB", "to issue", "a copy", "B/cycle", "on way", "to issue", "a copy",
               "B/cycle", "on way");
        const int R = 4096, K = 4096;
        uint16_t *A = dalloc<uint16_t>((size_t)R * K);
        CUDA_CHECK(cudaFuncSetAttribute(load_probe, cudaFuncAttributeMaxDynamicSharedMemorySize, LOAD_SMEM));
        for (int rows : {64, 128, 256}) {
            cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)R}, strides[1] = {(cuuint64_t)K * 2};
            cuuint32_t box[2] = {64, (cuuint32_t)rows}, es[2] = {1, 1};
            CUtensorMap m;
            CUDA_CHECK((cudaError_t)cuTensorMapEncodeTiled(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, A, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                                           CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                                           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
            const int bytes = rows * 128, n = rows == 64 ? 192 : rows == 128 ? 128 : 96;
            for (int depth : {1, 2, 3, 4, 6, 8, 12, 14, 16, 24, 28}) {
                if (depth * bytes > 224 * 1024) continue;
                double res[2][2];
                for (int all = 0; all < 2; all++) {
                    const int blocks = all ? sms : 1;
                    std::vector<double> a[2];
                    for (int rep = 0; rep < 10; rep++) {
                        load_probe<<<blocks, 64, LOAD_SMEM>>>(m, rows, depth, n, R - 256, K, out);
                        CUDA_CHECK(cudaDeviceSynchronize());
                        if (rep < 4) continue;
                        CUDA_CHECK(cudaMemcpy(h.data(), out, (size_t)sms * 8 * 8 * 4, cudaMemcpyDeviceToHost));
                        std::vector<double> x[2];
                        for (int b = 0; b < blocks; b++)
                            for (int j = 0; j < 2; j++) x[j].push_back(h[(size_t)b * 8 + j]);
                        for (int j = 0; j < 2; j++) a[j].push_back(med(x[j]));
                    }
                    res[all][0] = med(a[0]) / n, res[all][1] = med(a[1]) / n;
                }
                printf("%-9d %5d %9d | %9.0f %8.0f %8.1f %8.0f | %9.0f %8.0f %8.1f %8.0f\n", bytes, depth, depth * bytes / 1024, res[0][0], res[0][1],
                       bytes / res[0][1], depth * res[0][1], res[1][0], res[1][1], bytes / res[1][1], depth * res[1][1]);
                fflush(stdout);
            }
        }
        CUDA_CHECK(cudaFree(A));
    }

    // ---- part 8, second half (digit a)
    if (part('a')) {
        printf("\n== part 8a: the same copies from 1, 2 or 4 warps of a block at once, and with elect.sync. Cycles for a copy of the\n");
        printf("   block (the slowest warp's time / all copies) and bytes in a cycle, medians of the blocks and of 6 launches\n");
        printf("%-7s %-7s %5s %7s %-9s | %9s %8s %8s | %9s %8s %8s\n", "box", "warps", "depth", "on the", "who", "1 block:", "", "", "148 blks:", "", "");
        printf("%-7s %-7s %5s %7s %-9s | %9s %8s %8s | %9s %8s %8s\n", "bytes", "", "each", "way, KB", "issues", "to issue", "a copy", "B/cycle", "to issue",
               "a copy", "B/cycle");
        const int R = 4096, K = 4096;
        uint16_t *A = dalloc<uint16_t>((size_t)R * K);
        CUDA_CHECK(cudaFuncSetAttribute(load_probe2, cudaFuncAttributeMaxDynamicSharedMemorySize, LOAD_SMEM));
        struct Cfg {
            int rows, issuers, depth;
        };
        const Cfg cfgs[] = {{64, 1, 8},  {64, 2, 8},  {64, 4, 6},  {128, 1, 6}, {128, 2, 3}, {128, 2, 6},
                            {128, 4, 3}, {128, 1, 12}, {256, 1, 3}, {256, 1, 6}, {256, 2, 3}};
        for (const Cfg &g : cfgs) {
            cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)R}, strides[1] = {(cuuint64_t)K * 2};
            cuuint32_t box[2] = {64, (cuuint32_t)g.rows}, es[2] = {1, 1};
            CUtensorMap m;
            CUDA_CHECK((cudaError_t)cuTensorMapEncodeTiled(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, A, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                                           CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                                           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
            const int bytes = g.rows * 128, n = 96;
            for (int lean = 0; lean < 2; lean++) {
                double res[2][2];
                for (int all = 0; all < 2; all++) {
                    const int blocks = all ? sms : 1;
                    std::vector<double> a[2];
                    for (int rep = 0; rep < 10; rep++) {
                        load_probe2<<<blocks, 128, LOAD_SMEM>>>(m, g.rows, g.depth, n, R - 1024, K, g.issuers, lean, out);
                        CUDA_CHECK(cudaDeviceSynchronize());
                        if (rep < 4) continue;
                        CUDA_CHECK(cudaMemcpy(h.data(), out, (size_t)sms * 8 * 8 * 4, cudaMemcpyDeviceToHost));
                        std::vector<double> x[2];
                        for (int b = 0; b < blocks; b++)
                            for (int j = 0; j < 2; j++) {
                                double worst = 0;
                                for (int w = 0; w < g.issuers; w++) worst = std::max(worst, (double)h[(size_t)b * 8 + w * 2 + j]);
                                x[j].push_back(worst);
                            }
                        for (int j = 0; j < 2; j++) a[j].push_back(med(x[j]));
                    }
                    res[all][0] = med(a[0]) / (n * g.issuers), res[all][1] = med(a[1]) / (n * g.issuers);
                }
                printf("%-7d %-7d %5d %7d %-9s | %9.0f %8.0f %8.1f | %9.0f %8.0f %8.1f\n", bytes, g.issuers, g.depth, g.issuers * g.depth * bytes / 1024,
                       lean ? "elected" : "lane 0", res[0][0], res[0][1], bytes / res[0][1], res[1][0], res[1][1], bytes / res[1][1]);
                fflush(stdout);
            }
        }
        CUDA_CHECK(cudaFree(A));
    }

    // ---- part b
    if (part('b')) {
        printf("\n== part b: plain stores of 128 KB from the 8 warps of a block, against the kernel's TMA stores. Cycles until the\n");
        printf("   stores are issued (TMA: and in global memory), medians, and us from launch to launch in a row of 4000\n");
        printf("%-58s | %8s %8s | %8s %8s %9s\n", "", "1 block:", "", "148 blks:", "", "");
        printf("%-58s | %8s %8s | %8s %8s %9s\n", "kind", "issued", "in C", "issued", "in C", "period us");
        CUDA_CHECK(cudaFuncSetAttribute(plain_kinds, cudaFuncAttributeMaxDynamicSharedMemorySize, STORE_SMEM));
        cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows}, strides[1] = {(cuuint64_t)cols * 4};
        cuuint32_t box[2] = {32, 32}, es[2] = {1, 1};
        CUtensorMap m;
        CUDA_CHECK((cudaError_t)cuTensorMapEncodeTiled(&m, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, C, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                                       CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                                       CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
        const char *names[] = {"plain, a lane stores a row (16 B to each of 32 rows)", "plain, an instruction stores 512 B of one row",
                               "the same, read from shared memory first", "", "TMA, 4 boxes of 4 KB for a warp"};
        cudaEvent_t ea, eb;
        CUDA_CHECK(cudaEventCreate(&ea));
        CUDA_CHECK(cudaEventCreate(&eb));
        for (int kind : {0, 1, 2, 4}) {
            double res[2][2];
            for (int bi = 0; bi < 2; bi++) {
                const int blocks = bi ? sms : 1;
                std::vector<double> a[2];
                for (int rep = 0; rep < 14; rep++) {
                    CUDA_CHECK(cudaMemset(out, 0, (size_t)sms * 8 * 8 * 4));
                    plain_kinds<<<blocks, 256, STORE_SMEM>>>(m, C, kind, out);
                    CUDA_CHECK(cudaDeviceSynchronize());
                    if (rep < 6) continue;
                    CUDA_CHECK(cudaMemcpy(h.data(), out, (size_t)sms * 8 * 8 * 4, cudaMemcpyDeviceToHost));
                    std::vector<double> x[2];
                    for (int b = 0; b < blocks; b++)
                        for (int j = 0; j < 2; j++) {
                            double top = 0;
                            for (int w = 0; w < 8; w++) top = std::max(top, (double)h[((size_t)b * 8 + w) * 2 + j]);
                            x[j].push_back(top);
                        }
                    for (int j = 0; j < 2; j++) a[j].push_back(med(x[j]));
                }
                for (int j = 0; j < 2; j++) res[bi][j] = med(a[j]);
            }
            for (int i = 0; i < 1000; i++) plain_kinds<<<sms, 256, STORE_SMEM>>>(m, C, kind, out);
            CUDA_CHECK(cudaDeviceSynchronize());
            const int count = 4000;
            CUDA_CHECK(cudaEventRecord(ea));
            for (int i = 0; i < count; i++) plain_kinds<<<sms, 256, STORE_SMEM>>>(m, C, kind, out);
            CUDA_CHECK(cudaEventRecord(eb));
            CUDA_CHECK(cudaEventSynchronize(eb));
            float ms;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ea, eb));
            printf("%-58s | %8.0f %8.0f | %8.0f %8.0f %9.3f\n", names[kind], res[0][0], res[0][1], res[1][0], res[1][1], 1000.0 * ms / count);
            fflush(stdout);
        }
    }

    // ---- part c
    if (part('c') || part('e') || part('f')) {
        printf("\n== part c: cycles for one instruction of a kind in warp 8 of a block of 11 warps, medians of the blocks and of 6\n");
        printf("   launches. The other warps are gone, test a barrier in a loop, or sleep in a wait with a time limit. \"after\" is\n");
        printf("   the cycles from the completion of their barrier until warp 9 goes on\n");
        printf("%-44s %3s %-6s | %8s %8s %8s | %8s %8s %8s | %6s\n", "instruction", "n", "others", "lane 0:", "", "arrived", "elected:", "", "arrived", "after");
        printf("%-44s %3s %-6s | %8s %8s %8s | %8s %8s %8s | %6s\n", "", "", "", "1 block", "148 blks", "148 blks", "1 block", "148 blks", "148 blks", "");
        const int R = 4096, K = 4096;
        uint16_t *A = dalloc<uint16_t>((size_t)R * K);
        const char *names[] = {"the loop alone", "try_wait on a complete barrier", "arrive.expect_tx", "elect.sync", "TMA copy", "expect_tx and TMA copy",
                               "try_wait, expect_tx and TMA copy", "test_wait on a complete barrier", "test_wait on a barrier that is not complete",
                               "one read of the clock", "four reads of the clock", "a mark: read of the clock and a store", "a store to global memory"};
        const char *oth[] = {"gone", "loop", "sleep"};
        struct Cfg {
            int what, rows, n;
        };
        // part e is part c with only the kinds that part c did not have in its first run. part f: what the marks of
        // the kernel's trace cost
        const std::vector<Cfg> cfgs = part('c')   ? std::vector<Cfg>{{0, 8, 32}, {1, 8, 32}, {2, 8, 32}, {3, 8, 32}, {4, 8, 32}, {4, 128, 12}, {5, 8, 32},
                                                                     {5, 128, 12}, {6, 8, 32}, {6, 128, 12}, {7, 8, 32}, {8, 8, 32}}
                                        : part('e') ? std::vector<Cfg>{{1, 8, 32}, {7, 8, 32}, {8, 8, 32}}
                                                    : std::vector<Cfg>{{0, 8, 32}, {9, 8, 32}, {10, 8, 32}, {11, 8, 32}, {12, 8, 32}};
        for (const Cfg &g : cfgs) {
            cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)R}, strides[1] = {(cuuint64_t)K * 2};
            cuuint32_t box[2] = {64, (cuuint32_t)g.rows}, es[2] = {1, 1};
            CUtensorMap m;
            CUDA_CHECK((cudaError_t)cuTensorMapEncodeTiled(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, A, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                                           CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                                           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
            for (int others = 0; others < 3; others++) {
                double res[2][2][2], after = 0;
                for (int lean = 0; lean < 2; lean++)
                    for (int all = 0; all < 2; all++) {
                        const int blocks = all ? sms : 1;
                        std::vector<double> a[3];
                        for (int rep = 0; rep < 10; rep++) {
                            cost_any(g.what, m, blocks, g.rows, g.n, K, R - 1024, others, lean, out);
                            CUDA_CHECK(cudaDeviceSynchronize());
                            if (rep < 4) continue;
                            CUDA_CHECK(cudaMemcpy(h.data(), out, (size_t)sms * 8 * 8 * 4, cudaMemcpyDeviceToHost));
                            std::vector<double> x[3];
                            for (int b = 0; b < blocks; b++) {
                                x[0].push_back(h[(size_t)b * 8 + 0]);
                                x[1].push_back(h[(size_t)b * 8 + 1]);
                                x[2].push_back((int32_t)(h[(size_t)b * 8 + 4] - h[(size_t)b * 8 + 3]));
                            }
                            for (int j = 0; j < 3; j++) a[j].push_back(med(x[j]));
                        }
                        res[lean][all][0] = med(a[0]) / g.n, res[lean][all][1] = med(a[1]);
                        if (lean && all) after = med(a[2]);
                    }
                char label[80];
                if (g.what >= 4 && g.what <= 6) snprintf(label, sizeof label, "%s, %d B", names[g.what], g.rows * 128);
                else snprintf(label, sizeof label, "%s", names[g.what]);
                printf("%-44s %3d %-6s | %8.1f %8.1f %8.0f | %8.1f %8.1f %8.0f | %6.0f\n", label, g.n, oth[others], res[0][0][0], res[0][1][0], res[0][1][1],
                       res[1][0][0], res[1][1][0], res[1][1][1], others ? after : 0.0);
                fflush(stdout);
            }
        }
        CUDA_CHECK(cudaFree(A));
    }

    // ---- part d
    if (part('d')) {
        printf("\n== part d: one warp issues several TMA copies of 1 KB in each turn of its loop. Cycles for a turn and for a copy,\n");
        printf("   medians of the blocks and of 6 launches\n");
        printf("%-46s %4s | %8s %8s %8s %8s | %8s %8s %8s %8s\n", "copies", "in a", "lane 0:", "", "", "", "elected:", "", "", "");
        printf("%-46s %4s | %8s %8s %8s %8s | %8s %8s %8s %8s\n", "", "turn", "1 block", "", "148 blks", "", "1 block", "", "148 blks", "");
        printf("%-46s %4s | %8s %8s %8s %8s | %8s %8s %8s %8s\n", "", "", "turn", "copy", "turn", "copy", "turn", "copy", "turn", "copy");
        const int R = 4096, K = 4096, n = 16;
        uint16_t *A = dalloc<uint16_t>((size_t)R * K);
        cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)R}, strides[1] = {(cuuint64_t)K * 2};
        cuuint32_t box[2] = {64, 8}, es[2] = {1, 1};
        CUtensorMap m, m2;
        CUDA_CHECK((cudaError_t)cuTensorMapEncodeTiled(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, A, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                                       CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
        m2 = m;
        const char *names[] = {"one tensor map, the next columns each time", "two tensor maps in turn", "the same operands every time",
                               "128 bytes without a tensor map"};
        for (int mode = 0; mode < 4; mode++)
            for (int per : {1, 2, 4, 8}) {
                double res[2][2];
                for (int lean = 0; lean < 2; lean++)
                    for (int all = 0; all < 2; all++) {
                        const int blocks = all ? sms : 1;
                        std::vector<double> a;
                        for (int rep = 0; rep < 10; rep++) {
                            burst_any(per, mode, m, m2, A, blocks, n, K, R - 1024, lean, out);
                            CUDA_CHECK(cudaDeviceSynchronize());
                            if (rep < 4) continue;
                            CUDA_CHECK(cudaMemcpy(h.data(), out, (size_t)sms * 8 * 8 * 4, cudaMemcpyDeviceToHost));
                            std::vector<double> x;
                            for (int b = 0; b < blocks; b++) x.push_back(h[(size_t)b * 8]);
                            a.push_back(med(x));
                        }
                        res[lean][all] = med(a) / n;
                    }
                printf("%-46s %4d | %8.1f %8.1f %8.1f %8.1f | %8.1f %8.1f %8.1f %8.1f\n", names[mode], per, res[0][0], res[0][0] / per, res[0][1],
                       res[0][1] / per, res[1][0], res[1][0] / per, res[1][1], res[1][1] / per);
                fflush(stdout);
            }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaFree(A));
    }

    // ---- part 9
    if (part('h')) {
        printf("\n== part h: the first instructions of a block. Warp 8 of a block of 11 warps makes its barriers and one lane issues\n");
        printf("   four TMA copies of 16 KB. Cycles since the entry of the thread, medians of the blocks and of 6 launches\n");
        printf("%-34s %-8s | %6s %6s %6s %6s | %6s %6s %6s | %6s %6s %6s %6s | %7s\n", "what", "blocks", "start", "init", "fence", "sync", "prefch", "elect",
               "expect", "copy 1", "copy 2", "copy 3", "copy 4", "arrived");
        const int R = 4096, K = 4096;
        uint16_t *A = dalloc<uint16_t>((size_t)R * K);
        cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)R}, strides[1] = {(cuuint64_t)K * 2};
        cuuint32_t box[2] = {64, 128}, es[2] = {1, 1};
        CUtensorMap m;
        CUDA_CHECK((cudaError_t)cuTensorMapEncodeTiled(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, A, dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                                       CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
        CUDA_CHECK(cudaFuncSetAttribute(start_probe, cudaFuncAttributeMaxDynamicSharedMemorySize, LOAD_SMEM));
        const char *names[] = {"as the kernel does", "with a prefetch of the first box", "without the fence"};
        for (int mode = 0; mode < 3; mode++)
            for (int all = 0; all < 2; all++) {
                const int blocks = all ? sms : 1;
                std::vector<double> a[START_POINTS];
                for (int rep = 0; rep < 10; rep++) {
                    start_probe<<<blocks, 352, LOAD_SMEM>>>(m, 128, K, R - 1024, mode, out);
                    CUDA_CHECK(cudaDeviceSynchronize());
                    if (rep < 4) continue;
                    CUDA_CHECK(cudaMemcpy(h.data(), out, (size_t)sms * 8 * 8 * 4, cudaMemcpyDeviceToHost));
                    for (int j = 0; j < START_POINTS; j++) {
                        std::vector<double> x;
                        for (int b = 0; b < blocks; b++) x.push_back(h[(size_t)b * 16 + j]);
                        a[j].push_back(med(x));
                    }
                }
                printf("%-34s %-8d |", names[mode], blocks);
                for (int j = 0; j < START_POINTS; j++) printf(" %6.0f%s", med(a[j]), j == 3 || j == 6 || j == 10 ? " |" : "");
                printf("\n");
                fflush(stdout);
            }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaFree(A));
    }
    if (part('9')) {
        printf("\n== part 9: tcgen05.mma of one block, M = 128, K = 16. Cycles until `count` products are issued and until they are done,\n");
        printf("   medians of 148 blocks and of 6 launches\n");
        printf("%-5s %-22s | %8s %8s | %8s %8s | %8s %8s | %12s\n", "N", "who issues", "4 issued", "done", "16 issued", "done", "64 issued", "done",
               "a product");
        CUDA_CHECK(cudaFuncSetAttribute(mma_probe, cudaFuncAttributeMaxDynamicSharedMemorySize, MMA_SMEM));
        for (int n : {32, 64, 96, 128, 160, 192, 256})
            for (int lean = 0; lean < 2; lean++) {
                double res[3][2];
                int ci = 0;
                for (int count : {4, 16, 64}) {
                    std::vector<double> a[2];
                    for (int rep = 0; rep < 10; rep++) {
                        mma_probe<<<sms, 32, MMA_SMEM>>>(n, count, lean, out);
                        CUDA_CHECK(cudaDeviceSynchronize());
                        if (rep < 4) continue;
                        CUDA_CHECK(cudaMemcpy(h.data(), out, (size_t)sms * 8 * 8 * 4, cudaMemcpyDeviceToHost));
                        std::vector<double> x[2];
                        for (int b = 0; b < sms; b++)
                            for (int j = 0; j < 2; j++) x[j].push_back(h[(size_t)b * 8 + j]);
                        for (int j = 0; j < 2; j++) a[j].push_back(med(x[j]));
                    }
                    res[ci][0] = med(a[0]), res[ci][1] = med(a[1]);
                    ci++;
                }
                printf("%-5d %-22s | %8.0f %8.0f | %8.0f %8.0f | %8.0f %8.0f | %12.1f\n", n, lean ? "one lane by elect.sync" : "lane 0 alone", res[0][0],
                       res[0][1], res[1][0], res[1][1], res[2][0], res[2][1], (res[2][1] - res[1][1]) / 48.0);
                fflush(stdout);
            }
        CUDA_CHECK(cudaGetLastError());
    }
    if (part('g')) {
        printf("\n== part g: tcgen05.mma of one block with M = 64 and M = 128, K = 16, one lane by elect.sync. Cycles until `count`\n");
        printf("   products are issued and until they are done, medians of 148 blocks and of 6 launches\n");
        printf("%-5s %-5s | %8s %8s | %8s %8s | %8s %8s | %12s\n", "M", "N", "4 issued", "done", "16 issued", "done", "64 issued", "done", "a product");
        CUDA_CHECK(cudaFuncSetAttribute(mma_probe, cudaFuncAttributeMaxDynamicSharedMemorySize, MMA_SMEM));
        for (int m : {64, 128})
            for (int n : {64, 128, 256}) {
                double res[3][2];
                int ci = 0;
                for (int count : {4, 16, 64}) {
                    std::vector<double> a[2];
                    for (int rep = 0; rep < 10; rep++) {
                        mma_probe<<<sms, 32, MMA_SMEM>>>(n, count, 1, out, m);
                        CUDA_CHECK(cudaDeviceSynchronize());
                        if (rep < 4) continue;
                        CUDA_CHECK(cudaMemcpy(h.data(), out, (size_t)sms * 8 * 8 * 4, cudaMemcpyDeviceToHost));
                        std::vector<double> x[2];
                        for (int b = 0; b < sms; b++)
                            for (int j = 0; j < 2; j++) x[j].push_back(h[(size_t)b * 8 + j]);
                        for (int j = 0; j < 2; j++) a[j].push_back(med(x[j]));
                    }
                    res[ci][0] = med(a[0]), res[ci][1] = med(a[1]);
                    ci++;
                }
                printf("%-5d %-5d | %8.0f %8.0f | %8.0f %8.0f | %8.0f %8.0f | %12.1f\n", m, n, res[0][0], res[0][1], res[1][0], res[1][1], res[2][0],
                       res[2][1], (res[2][1] - res[1][1]) / 48.0);
                fflush(stdout);
            }
        CUDA_CHECK(cudaGetLastError());
    }
    // ---- part j
    if (part('j')) {
        printf("\n== part j: the first reads of the arguments of a kernel (4,608 bytes). Warp 8 of a block of 11 warps reads ten\n");
        printf("   words one after the other. Cycles for each read with its store and its read of the clock (the first: since\n");
        printf("   the entry of the thread), medians of the blocks and of 6 launches. The words, as offsets in bytes:\n");
        printf("%-44s %-6s | %5s %5s %5s %5s %5s %5s %5s %5s %5s %5s | %6s\n", "what", "blocks", "0", "4", "256", "260", "1024", "2048", "4096", "4160",
               "4176", "4128", "all");
        static SpinPad pad_words;
        const char *names[] = {"the other warps leave", "warps 0 to 7 each read one of the words", "warp 8 reads a word of each line first",
                               "all reads go to word 0", "the other warps run a loop"};
        for (int mode = 0; mode < 5; mode++)
            for (int all = 0; all < 2; all++) {
                const int blocks = all ? sms : 1;
                std::vector<double> a[CONST_POINTS];
                for (int rep = 0; rep < 10; rep++) {
                    CUDA_CHECK(cudaMemset(out, 0, (size_t)sms * 16 * 4));
                    const_probe<<<blocks, 352>>>(pad_words, mode, out);
                    CUDA_CHECK(cudaDeviceSynchronize());
                    if (rep < 4) continue;
                    CUDA_CHECK(cudaMemcpy(h.data(), out, (size_t)sms * 16 * 4, cudaMemcpyDeviceToHost));
                    for (int j = 0; j < CONST_POINTS; j++) {
                        std::vector<double> x;
                        for (int b = 0; b < blocks; b++) x.push_back((double)h[(size_t)b * 16 + j] - (j ? (double)h[(size_t)b * 16 + j - 1] : 0.0));
                        a[j].push_back(med(x));
                    }
                }
                printf("%-44s %-6d |", names[mode], blocks);
                double sum = 0;
                for (int j = 0; j < CONST_POINTS; j++) printf(" %5.0f", med(a[j])), sum += med(a[j]);
                printf(" | %6.0f\n", sum);
                fflush(stdout);
            }
        CUDA_CHECK(cudaGetLastError());
    }
    printf("probe finished\n");
    return 0;
}
