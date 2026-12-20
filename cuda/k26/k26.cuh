#pragma once

// Kernel 26: C (M x N, FP32) = A (M x K, BF16) * B (BF16) on the tensor cores of a Blackwell GPU (sm_100a), for any
// M and for the K and N below.
//
//   A is row-major, M x K. K must be a multiple of 8.
//   B is row-major, either K x N (BT = 0; N must be a multiple of 8) or N x K (BT = 1, the layout of the weight of
//   a linear layer, so C = A * B^T; N must be a multiple of 4).
//   The rules come from TMA, which needs every row of A, B and C to start on a multiple of 16 bytes.
//   gemm_init refuses other sizes and says which rule failed.
//
// There are two kernels with the same body (run below).
//
// gemm: a cluster of two blocks on two SMs computes tiles of 256 x 256 of C with tcgen05.mma.cta_group::2. Block r of
// the cluster holds rows 128r to 128r + 127 of the tile: its 128 rows of A, its half of the tile of B, and its
// 128 x 256 sums in its own tensor memory.
//
// gemm1: one block computes tiles of 128 rows by itself, with its 128 rows of A and the whole tile of B. A tile is
// 128 or 256 columns wide (Options::tile_cols). The planner takes gemm1 when C has at most one tile of 128 x 256 for
// each SM, and when C has at most 128 rows, where the second block of a cluster would compute rows that are not in
// C. It takes tiles of 128 columns if C has at most one tile of 128 x 128 for each SM (choose_shape in plan26.h,
// with what was measured). A block with a tile of 128 x 128 copies 32 KB for a step, as a block of a cluster does,
// and it writes half as many sums out, which is most of the run time of a short product. With a tile of 128 x 256 a
// block copies 48 KB for a step.
//
// The host decides what every cluster does and passes a plan (plan26.h): for each cluster a list of items. An item
// is a tile of C, or a piece of one along k, with the step of the cluster's stream at which it starts. The cluster
// runs one stream of steps. In step s it copies one tile of A and one tile of B (64 wide along k) for each item that
// is active in s. Item i uses the sums of set i % 2 in tensor memory, so two items can be active at once. They then
// lie in the same 256 rows of C, so that one tile of A serves both, or in the same columns, so that one tile of B
// serves both, and they use the same k in every shared step. Such a step copies three tiles for two tiles of C.
// (What is said of a cluster here holds for the single block of gemm1, whose items share no steps.)
//
// A tile that is cut along k is written in one of two ways. Zeroed first: the pieces are the first items of their
// clusters. When the launch starts, write-out warps of the pieces store zeros to the tile and set a flag in global
// memory for each part, and every piece adds its sums with TMA's reduce-add when they are done. No piece waits for
// the sums of another. Otherwise one piece stores its sums and sets the flags, and the other pieces add theirs after
// they have seen the flag.
//
// Shared memory holds 12 units of 16 KB in a ring. In a cluster a step with one item takes two units (A, B) and a
// step with two items takes three. Steps of one item start at an even unit and steps of two items at a multiple of
// three, so the tiles of a step never wrap around the end of the ring. At most 6 steps are loaded ahead of the tensor
// cores. In gemm1 every step takes three units if the plan has tiles of 256 columns (A, and B in the two units after
// it), and 4 steps are loaded ahead. If all its tiles have 128 columns, a step takes two units and 6 steps are loaded
// ahead.
//
// The first item of every cluster comes with the arguments of the kernel (Heads), so a cluster with one item reads
// nothing of the plan from global memory. A cluster with more items copies its record to shared memory when it
// starts, every thread one word.
//
// A block has 11 warps. Warps 0 to 7 write the sums out: when an item is done, each of them reads its 32 rows x 128
// columns of the set into registers at once, and the set goes back to the tensor cores. The warps then store their
// four boxes of 32 x 32 from the registers. Warp 8 issues the copies of A and warp 10 the copies of B: a warp is
// held for about 150 cycles by every copy that it issues, two warps issue at the same time, and an SM takes in about
// 112 bytes in a cycle whatever the number of warps. Warp 9 (of block 0 in a cluster) issues the products. It gives
// the tensor memory back once the stores of the last item are issued, while they still run.
//
// How a block starts. The copy warp makes the barriers of its block, one lane each. Every warp of a cluster then
// meets at one barrier of the cluster, after which the barriers of both blocks exist, and the copy threads ask for
// the first tiles. The tensor memory is taken while those tiles are on their way. A block without a cluster uses a
// barrier of its own, and its copy warps then ask for the first 4 steps of its first item at once, before they set
// up their loop (K26_PRIME).
//
// How a block ends. An SM stores about 29.5 bytes in a cycle with TMA, which is less than the eight warps offer, so
// a block ends about 4,400 cycles after the first store of its last item is issued. The way from the sums to that
// store is kept short: each warp sends its first box by itself, and its other three boxes follow.
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <cstdlib>
#include <string>
#include <vector>

#include "plan26.h"
#include "tmem_ld.h"

namespace k26 {

constexpr int ROWS = 128;        // rows of a tile of C in one block
constexpr int KW = 64;           // width of a step along k
constexpr int UNIT = 16384;      // bytes of a tile of A, or of a whole tile of B, in one block
constexpr int UNITS = 12;        // units in the ring
constexpr int STEPS_AHEAD = 6;   // most steps that are loaded and not yet used: one pair of barriers each
constexpr int AHEAD1 = UNITS / 3; // the same for a block that computes tiles by itself: its steps take three units
static_assert(UNITS / 2 <= STEPS_AHEAD, "steps of two units of a block that works alone: one pair of barriers each");
// A copy warp waits only at the barrier of the latest step that must be done before its next steps (see the copy
// loops). The test of a barrier is right only if the use of the same barrier one lap of the ring before is known to
// be done, so a wait must never move on by STEPS_AHEAD steps or more. A wait moves on by
// steps of the turn - 1 + lead of the turn before - lead of this turn. Every lead is between 1 and STEPS_AHEAD. Two
// steps go in one turn only with a lead of UNITS / 2 in a cluster, or with a lead that never changes in a block that
// works alone, so the asserts below keep every wait inside one lap
static_assert(UNITS / 2 == STEPS_AHEAD, "two steps in a turn: their lead must be the largest lead");
static_assert(UNITS / 3 >= 1 && UNITS / 3 <= STEPS_AHEAD, "the lead of steps of three units");
constexpr int THREADS = 352;     // threads of a block
constexpr int OUT_WARPS = 8;     // warps that write the sums out
constexpr int COPY_WARP = 8, PRODUCT_WARP = 9, COPY_WARP2 = 10;
constexpr int BOX_BYTES = 32 * 32 * 4; // a box of 32 x 32 sums on its way to C
constexpr int TMEM_COLUMNS = 512;      // two sets of 256 columns
constexpr int SMEM_BYTES = UNITS * UNIT + OUT_WARPS * BOX_BYTES + 1024;
constexpr int FLAGS_PER_TILE = 2 * OUT_WARPS; // one flag for each block of the pair and write-out warp
constexpr int ITEM_WORDS = 4;                 // words of an item in the plan (see Plan::words)
constexpr int REC_WORDS = 320;                // words of a cluster's record that the block keeps in shared memory
constexpr int ITEMS_IN_SMEM = REC_WORDS / ITEM_WORDS; // items of a cluster that the block keeps in shared memory
constexpr int TRACE_WORDS = 96;               // words of a block in the trace of a build with K26_TRACE
constexpr int TRACE_END = 24;                 // from this word: the timer when each write-out warp was done
constexpr int TRACE_STEPS = 16;               // from word 32: when the tiles of the first steps had arrived, from word 48: when they were asked for
// Words 64 to 75 are marks of the start, all of lane 0 of the first copy warp unless named: 64 the first item is
// read from the arguments, 65 before the barriers are made, 66 after mbarrier.init, 67 after the barrier of the start,
// 68 the copy branch starts, 69 before elect.sync of the first turn, 70 after it, 71 after the first
// mbarrier.arrive.expect_tx, 72 after the first copy, 73 the same for the second copy warp, 74 the product warp starts
// to wait for the first tiles
// Words of the trace that are sums of cycles: 6: the copy thread waited for room in the ring. 11: the product thread
// waited for the tiles of a step. 22: the product thread issued products and commits (it waits in them while the
// tensor cores are busy). 21: the steps of the block
constexpr int HEAD_CLUSTERS = 192;            // most clusters of a plan: the kernel gets the first item of each in its arguments

// The first item of every cluster, as Plan::words packs an item. Word 1 is 0 for a cluster without items, and its
// bit 30 says that the cluster has more items, which it reads from the plan in global memory
struct Heads {
    static constexpr int items = 1;
    uint32_t w[HEAD_CLUSTERS][ITEM_WORDS];
};

struct Args {
    const uint32_t *plan; // the words of the plan: a record of stride words for every cluster
    unsigned int *flags;  // FLAGS_PER_TILE flags for every tile that is cut
    uint32_t *trace;      // only read by a build with K26_TRACE: TRACE_WORDS words for every block
    int M, N;             // rows and columns of C
    int num_k;            // k steps of a whole tile
    int stride;           // words of a cluster's record in the plan
    int b_chunks;         // BT 0: groups of 64 columns of B that map_B holds
    int b1_chunks;        // BT 0: groups of 64 columns of B that map_B1 holds
    uint32_t epoch;       // number of the launch, shifted left by 4. A flag of this launch is epoch + a count
    int stagger, pace;    // cycles between the first stores of two write-out warps, and between the stores of a warp
    int defer;            // boxes (of 4) of a cluster's second to last item that wait until all copies are asked for
    int raise_mode;       // a piece that other pieces wait for: bit 0: its stores are not spread out in time,
                          // bit 1: its lines of C are not marked to leave L2 first
    int step_units;       // units of the ring that a step of a block without a cluster takes: 3, or 2 if all its tiles
                          // are 128 columns wide, so that 6 steps are loaded ahead and not 4
    int issuers;          // warps of a block that issue copies. 2: warp 8 the tiles of A and warp 10 the tiles of B.
                          // 1: warp 8 all of them
    int zmode;            // the fences at the flags of cut tiles, for measurements. Bit 0: a warp sets its flag without a
                          // fence after cp.async.bulk.wait_group has seen its stores done. Bit 1: a warp that has read
                          // its flag adds without a fence. Bit 4: the fences are fence.proxy.async for all of memory,
                          // and not fence.proxy.async.global
};

// The barriers of a block lie in one array, so that every lane of the copy warp makes one of them without a branch
constexpr int B_FULL = 0;                          // STEPS_AHEAD barriers: the tiles of a step have arrived in both blocks
constexpr int B_EMPTY = B_FULL + STEPS_AHEAD;      // STEPS_AHEAD barriers: the tensor cores are done with the tiles of a step
constexpr int B_TMEM_FULL = B_EMPTY + STEPS_AHEAD; // 2 barriers: the sums in set a are done
constexpr int B_TMEM_EMPTY = B_TMEM_FULL + 2;      // 2 barriers: warps 0 to 7 of both blocks have read set a
constexpr int B_LOADS_DONE = B_TMEM_EMPTY + 2;     // this block's copy warps have asked for all its tiles
constexpr int B_TMEM_READ = B_LOADS_DONE + 1;      // warps 0 to 7 of this block have the sums of its last item in registers
constexpr int B_PEER_READY = B_TMEM_READ + 1;      // block 1 has taken its tensor memory
constexpr int BARS = B_PEER_READY + 1;
static_assert(BARS <= 32, "one lane of the copy warp for each barrier");

#ifdef K26_TRACE
// A build with K26_TRACE keeps a few marks: cycles since the thread entered the kernel, for one point of the block's
// run. They lie outside the loops of the steps. A build with K26_TRACE_FULL as well keeps the marks of the start and of
// every step and the sums of cycles inside the loops. A mark is a read of the clock and a store, and it costs the
// thread tens of cycles, so the full trace changes the pace of the loops that it measures
#define K26_MARK(i) (args.trace[(size_t)blockIdx.x * TRACE_WORDS + (i)] = clock32() - c_entry)
#define K26_PUT(i, v) (args.trace[(size_t)blockIdx.x * TRACE_WORDS + (i)] = (v))
#ifdef K26_TRACE_FULL
#define K26_MARKF(i) K26_MARK(i)
// a sum of cycles that a thread spends in one part of its loop: v += the cycles since t
#define K26_SUM(v) uint32_t v = 0
#define K26_FROM(t) const uint32_t t = clock32()
#define K26_TO(v, t) (v += clock32() - t)
#else
#define K26_MARKF(i) ((void)0)
#define K26_SUM(v) const uint32_t v = 0
#define K26_FROM(t) ((void)0)
#define K26_TO(v, t) ((void)0)
#endif
#else
#define K26_MARK(i) ((void)0)
#define K26_MARKF(i) ((void)0)
#define K26_SUM(v) ((void)0)
#define K26_FROM(t) ((void)0)
#define K26_TO(v, t) ((void)0)
#define K26_PUT(i, v) ((void)0)
#endif

// K26_LEAN. Bit 0: all lanes of the product warp run its loop, and one lane, which elect.sync names for each step,
// issues the products and the commit. Bit 1: the same for the copy warps and their copies. Without a bit only lane 0
// runs that loop, and the compiler puts every one of its tensor core and TMA instructions into a loop of its own
// that names a lane and goes around until no lane is left: four products then take the thread about 310 cycles and
// not 130. Both bits are set unless a build asks for something else, to measure it
#ifndef K26_LEAN
#define K26_LEAN 3
#endif
// K26_POLL: the waits of every step that use mbar_poll and not mbar_wait. Bit 0: the product warp's wait for the tiles
// of a step. Bit 1: the copy warps' wait for room in the ring.
// K26_BATCH: steps of tiles of 128 columns that a copy warp asks for in one turn of its loop (1 or 2).
// Both were measured on a B200 against the same build without them, on seven sizes. Two steps in a turn changed no
// time by more than the spread of the runs. The waits with mbarrier.test_wait made the launches of 1024 to 1536
// squared 0.1 to 0.3 us slower. So the defaults are one step in a turn and mbar_wait
#ifndef K26_POLL
#define K26_POLL 0
#endif
#ifndef K26_BATCH
#define K26_BATCH 1
#endif
// K26_PRIME: a block that computes tiles by itself asks for this many steps of its first item before its copy warps
// set up their loop (0 to 4, 0 switches the early ask off). A copy warp runs about 100 instructions and reads six
// words of the arguments for the first time between the barrier of the start and the first turn of its loop, so
// without the early ask the first tiles are asked for about 600 cycles later than they could be. At most 4 steps:
// so many fit in the ring with either width of tile.
// K26_EARLY_AT: where the copy warps ask early. 0: right after the barrier of the start. 2: as the first thing of
// their own part of the kernel, after the words of a cluster with more items are shared.
// Measured on a B200 against the same build with K26_PRIME 0, which is the kernel as it was before (out/k.gpu.log):
// with 4 steps at place 0 the first tiles of 1536 cubed arrive about 335 cycles earlier, and a launch took 0.15 to
// 0.3 us less (1.8 to 4.1%) on all seven sizes with B stored as K x N, from 640x64x640 to 2048 cubed. With B stored
// as N x K, 128x7168x576 took 1.8% less, 4096x1792x256 took 2.1% more, and 4096x7168x256 moved less than the clock
// did. 2 steps and place 2 gave the same total within 0.2% and no size where all of them agree, so the defaults are
// 4 steps at place 0.
// The compiler writes the loops of the steps in a short form or in a long form, and the code before the loops
// decides which. The same early ask written as lambdas that capture by reference, with the code of the barriers
// moved, gave the long form in every kernel, also with K26_PRIME 0: the product loop of gemm1 grew from 35 to 55
// instructions with an ELECT, a BRA.DIV and a YIELD in every turn, and a step of a 128 x 128 tile took about 400
// cycles in place of 279. Which of those changes causes it was not found. So the early ask is a function of its own
// behind #if, and a change before the loops is checked in the machine code (cuobjdump -sass): the product loop of
// gemm1 has 36 instructions with no ELECT, BRA.DIV or YIELD, and with K26_PRIME 0 all four kernels have the same
// instructions as before
#ifndef K26_PRIME
#define K26_PRIME 4
#endif
#ifndef K26_EARLY_AT
#define K26_EARLY_AT 0
#endif
static_assert(K26_PRIME >= 0 && K26_PRIME <= UNITS / 3 && K26_PRIME < STEPS_AHEAD, "the early steps need room in the ring and a barrier each");

// ---- PTX
// true in one lane of the warp. All lanes of the warp must run it
__device__ __forceinline__ bool elect_one() {
    uint32_t pred = 0;
    asm volatile("{\n .reg .b32 rx;\n .reg .pred px;\n elect.sync rx|px, %1;\n @px mov.s32 %0, 1;\n}\n" : "+r"(pred) : "r"(0xFFFFFFFF));
    return pred != 0;
}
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
__device__ __forceinline__ void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
    uint32_t done = 0;
    while (!done) {
        asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                     : "=r"(done)
                     : "r"(bar), "r"(parity)
                     : "memory");
    }
}
// true if the phase of the barrier is complete. It does not wait
__device__ __forceinline__ bool mbar_test(uint32_t bar, uint32_t parity) {
    uint32_t done;
    asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(done)
                 : "r"(bar), "r"(parity)
                 : "memory");
    return done != 0;
}
// Waits as mbar_wait does, with the test that does not block. Measured in warp 8 of a block: mbarrier.try_wait takes
// 125 cycles on a complete barrier, and a warp that waits in mbar_wait goes on about 133 cycles after the barrier
// completes. mbarrier.test_wait takes 27 cycles, complete or not
__device__ __forceinline__ void mbar_poll(uint32_t bar, uint32_t parity) {
    while (!mbar_test(bar, parity)) {
    }
}
// The fence between a flag of a cut tile and the TMA stores to C that the flag stands for. TMA reads and writes C
// through the async proxy and the flag is an ordinary store, and the fence orders the two. C is in global memory, so
// the fence for global memory is enough. It takes about 100 cycles, and the one for all of memory 400 to 1,900
__device__ __forceinline__ void flag_fence(int zmode, int off_bit) {
    if (zmode & off_bit) return;
    if (zmode & 16) asm volatile("fence.proxy.async;\n" ::: "memory");
    else asm volatile("fence.proxy.async.global;\n" ::: "memory");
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
// The barrier of the cluster. It is complete when every thread of both blocks has arrived. The arrival is the relaxed
// form: it orders nothing in memory by itself and so needs no memory barrier, which costs a warp about 450 cycles.
// The barriers that a block made are seen by the other block because of fence.mbarrier_init.release.cluster before
// the arrival, and nothing else that a block writes before this barrier is read by the other block
__device__ __forceinline__ void cluster_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory"); }
// The same for a block without a cluster: barrier 1 of the block (0 is __syncthreads), which all its 352 threads take
// part in. Warp 8 arrives and goes on, the other warps wait
static_assert(THREADS == 352, "the thread count of bar.arrive and bar.sync below");
__device__ __forceinline__ void block_arrive() { asm volatile("bar.arrive 1, 352;\n" ::: "memory"); }
__device__ __forceinline__ void block_wait() { asm volatile("bar.sync 1, 352;\n" ::: "memory"); }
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
// the same product and the same commit for a block that computes tiles by itself: 128 rows, all of B in its own shared memory
__device__ __forceinline__ void umma1(uint32_t tmem_d, uint64_t desc_a, uint64_t desc_b, uint32_t idesc, uint32_t accumulate) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %4, 0;\n"
                 " tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}\n" ::"r"(tmem_d),
                 "l"(desc_a), "l"(desc_b), "r"(idesc), "r"(accumulate));
}
__device__ __forceinline__ void umma_commit1(uint32_t bar) {
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n" ::"r"(bar) : "memory");
}
// TMA copy of one box from global memory to this block's shared memory, for a block without a cluster
__device__ __forceinline__ void tma_load1(uint32_t dst, const CUtensorMap *map, int x, int y, uint32_t bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::"r"(dst),
                 "l"(map), "r"(x), "r"(y), "r"(bar)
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
    uint32_t zero; // bit 8: the tile is zeroed first, bits 0 to 7: the write-out warps of this cluster that store the zeros
};
// the four words of an item, as Plan::words packs them. G: blocks that compute a tile together
template <int G> __device__ __forceinline__ It item_of(const uint32_t *p) {
    It r;
    const uint32_t a = p[1], b = p[2], c = p[3];
    r.s0 = (int)p[0], r.e = r.s0 + (int)(a & 0xFFFFF);
    const bool zf = (a >> 29) & 1;
    r.wait = zf ? 0 : (a >> 20) & 15, r.raise = zf ? 0 : (a >> 24) & 15, r.width = (a >> 28) & 1 ? 128 : 256;
    r.zero = zf ? 256 | ((a >> 20) & 255) : 0;
    r.k0 = (int)(b & 0xFFFFF), r.slot = b >> 20;
    r.row = (int)(c & 0xFFFF) << (G == 2 ? 8 : 7), r.col = (int)(c >> 16) << 7;
    return r;
}

// The body of both kernels. G: blocks that compute a tile together: 2 in gemm, 1 in gemm1
#if K26_PRIME > 0
// The early ask of a block that computes tiles by itself. A copy warp asks for its tiles of the first steps of the
// first item, which starts at step 0, at unit 0 and at barrier 0, and returns how many steps it asked for: the loop
// of the copy warp goes on at that step. Only the fields of the item that the copies need are read here. The
// barriers must exist. All lanes of the warp run it
template <int BT>
__device__ __forceinline__ int ask_early(const CUtensorMap *const map_A, const CUtensorMap *const map_B, const CUtensorMap *const map_B2,
                                         const CUtensorMap *const map_B1, const Args &args, const uint32_t *const head, const uint32_t smem,
                                         const uint32_t bars0, const bool first_warp, const int lane) {
    const bool do_a = first_warp, do_b = args.issuers == 2 ? !first_warp : first_warp;
    if (!(do_a || do_b)) return 0;
    const uint32_t head1 = head[1], hc = head[3];
    const uint32_t steps = head1 & 0xFFFFF;
    const bool wide = !((head1 >> 28) & 1);
    const int row = (int)(hc & 0xFFFF) << 7, col = (int)(hc >> 16) << 7;
    const uint32_t su = (uint32_t)args.step_units, k_end = (uint32_t)args.num_k * KW;
    const uint32_t bytes = (do_a ? UNIT : 0) + (do_b ? (wide ? 2 * UNIT : UNIT) : 0);
    const int primed = (int)min(steps, (uint32_t)K26_PRIME);
    if ((K26_LEAN & 2) ? elect_one() : lane == 0) {
        uint32_t kk = (head[2] & 0xFFFFF) * KW;
#pragma unroll
        for (int p = 0; p < K26_PRIME; p++) {
            if (p < primed) {
                const uint32_t fb = bars0 + 8u * (uint32_t)(B_FULL + p);
                const uint32_t dst = smem + (uint32_t)p * su * UNIT;
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(fb), "r"(bytes) : "memory");
                if (do_a) tma_load1(dst, map_A, (int)kk, row, fb);
                if (do_b) {
                    // the tile of B, as in the loop of the copy warp
                    const uint32_t db = dst + UNIT;
                    const CUtensorMap *const map = wide ? map_B1 : map_B;
                    const int groups = wide ? 4 : 2;
                    if (BT) tma_load1(db, map, (int)kk, col, fb);
                    else if ((col >> 6) + groups <= (wide ? args.b1_chunks : args.b_chunks))
                        asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
                                     "[%0], [%1, {%5, %2, %3}], [%4];\n" ::"r"(db),
                                     "l"(map), "r"(kk), "r"(col >> 6), "r"(fb), "r"(0)
                                     : "memory");
                    else
                        for (int i = 0; i < groups; i++) tma_load1(db + i * (UNIT / 2), map_B2, col + 64 * i, (int)kk, fb);
                }
                kk += KW;
                if (kk == k_end) kk = 0;
            }
        }
    }
    return primed;
}
#endif

template <int BT, int G, class H>
__device__ __forceinline__ void run(const CUtensorMap *const map_A, const CUtensorMap *const map_B, const CUtensorMap *const map_B2,
                                    const CUtensorMap *const map_B1, const CUtensorMap *const map_C, const H *const heads,
                                    const Args &args) {
    extern __shared__ uint8_t smem_raw[];
    // the same offsets in both blocks. Only block 0's full, tmem_empty and peer_ready are used
    __shared__ __align__(8) uint64_t bars[BARS];
    __shared__ uint32_t tmem_base;
    __shared__ uint32_t item_count;   // items of this cluster, if it has more than one
    __shared__ uint32_t rec[REC_WORDS]; // the first ITEMS_IN_SMEM items of such a cluster
#ifdef K26_TRACE
    const uint32_t c_entry = clock32();
    if (threadIdx.x == 0) args.trace[(size_t)blockIdx.x * TRACE_WORDS + 12] = timer32();
#endif

    const uint32_t smem0 = (uint32_t)__cvta_generic_to_shared(smem_raw);
    const uint32_t smem = (smem0 + 1023) & ~1023u;
    const uint32_t bars0 = (uint32_t)__cvta_generic_to_shared(bars);
    auto bar = [&](int i) { return bars0 + 8u * (uint32_t)i; };

    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    uint32_t rank = 0;
    if (G == 2) asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(rank));
    const int cluster = G == 2 ? blockIdx.x / 2 : blockIdx.x;
    // The first item of the cluster is in the arguments of the kernel: no trip to L2 for it
    const uint32_t *const head = heads->w[cluster];
    const uint32_t head1 = head[1];
    if ((head1 & 0xFFFFF) == 0) return; // the plan has no work for this cluster. Both of its blocks leave here
    const It it0 = item_of<G>(head);
    const bool more = H::items == 1 && ((head1 >> 30) & 1);
#ifdef K26_TRACE
    if (threadIdx.x == COPY_WARP * 32) K26_MARKF(64);
#endif
    const uint32_t *my = args.plan + (size_t)cluster * (size_t)args.stride; // word 0: items, from word 4: the items
    // A cluster with more items: every thread asks for one word of the cluster's record here and uses it after the
    // barrier, so the words are on their way from L2 while the block starts
    uint32_t word = 0, count = 1;
    if (more) {
        if (threadIdx.x < REC_WORDS) word = my[4 + threadIdx.x];
        count = my[0];
    }

    if (warp == COPY_WARP) {
        // The copy warp makes the barriers of its block: lane i makes barrier i, all lanes at once and without a
        // branch. Most barriers count one arrival. The others are named by a mask of lanes each
        const uint32_t of_g = (1u << STEPS_AHEAD) - 1; // full: one arrival from each copy warp of each block
        const uint32_t of_gw = 3u << B_TMEM_EMPTY;     // tmem_empty: one from each write-out warp of each block
        const uint32_t of_w = 1u << B_TMEM_READ;       // tmem_read: one from each write-out warp of this block
        const uint32_t of_c = 1u << B_LOADS_DONE;      // loads_done: one from each copy warp of this block
        const int arrivals = 1 + (int)((of_g >> lane) & 1) * (G * args.issuers - 1) + (int)((of_gw >> lane) & 1) * (G * OUT_WARPS - 1) +
                             (int)((of_w >> lane) & 1) * (OUT_WARPS - 1) + (int)((of_c >> lane) & 1) * (args.issuers - 1);
        if (lane == 0) K26_MARKF(65);
        if (lane < BARS) mbar_init(bars0 + 8u * (uint32_t)lane, arrivals);
        if (lane == 0) K26_MARKF(66);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
        __syncwarp();
        if (lane == 0) K26_MARKF(15);
    }
    // The one barrier of the start: after it the barriers of both blocks exist. In a cluster every warp arrives and
    // waits. A block without a cluster uses a barrier of its own, at which warp 8, which made the barriers, only arrives
    if (G == 2) {
        cluster_arrive();
        cluster_wait();
    } else if (warp == COPY_WARP) block_arrive();
    else block_wait();
    if (threadIdx.x == 0) K26_MARKF(14);
#if K26_PRIME > 0
    int primed = 0; // steps that the early ask took
    if (K26_EARLY_AT == 0 && G == 1 && (warp == COPY_WARP || warp == COPY_WARP2)) {
        primed = ask_early<BT>(map_A, map_B, map_B2, map_B1, args, head, smem, bars0, warp == COPY_WARP, lane);
#ifdef K26_TRACE
        if (threadIdx.x == COPY_WARP * 32) K26_MARK(17);
#endif
    }
#endif
#ifdef K26_TRACE
    if (threadIdx.x == COPY_WARP * 32) K26_MARKF(67);
#endif
    // The short queue format packs (count - 1) in the two unused high bits.
    int n_items = H::items == 1 ? 1 : 1 + int(head1 >> 30);
    if (more) {
        if (threadIdx.x < REC_WORDS) rec[threadIdx.x] = word;
        if (threadIdx.x == 0) item_count = count;
        __syncthreads();
        n_items = (int)item_count;
    }
    if (threadIdx.x == 0) K26_MARKF(0);
    if (warp == PRODUCT_WARP) {
        // The tensor memory is taken while the first tiles are on their way: the copy thread asks for them now
        if (G == 2) {
            asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;\n" ::"r"(
                             (uint32_t)__cvta_generic_to_shared(&tmem_base)),
                         "r"(TMEM_COLUMNS));
            asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;\n");
        } else {
            asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n" ::"r"(
                             (uint32_t)__cvta_generic_to_shared(&tmem_base)),
                         "r"(TMEM_COLUMNS));
            asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n");
        }
        if (lane == 0) K26_MARKF(16);
        // block 0 issues the products for both blocks, and block 1 must have its tensor memory by then
        if (G == 2 && rank == 1 && lane == 0) mbar_arrive_block0(bar(B_PEER_READY));
    }
    // item t of this cluster. Only a cluster with more than ITEMS_IN_SMEM items reads the later ones from the plan
    auto item = [&](int t) -> It {
        if (t == 0) return it0;
        if constexpr (H::items > 1) return item_of<G>(head + ITEM_WORDS * t);
        if (t < ITEMS_IN_SMEM) return item_of<G>(rec + ITEM_WORDS * t);
        return item_of<G>(my + 4 + ITEM_WORDS * t);
    };
    // the whole tensor memory is allocated, so it starts at column 0: set a is columns 256a to 256a + 255

    if (warp == COPY_WARP || warp == COPY_WARP2) {
        // What this warp copies: the tiles of A, the tiles of B, or both. Each copy warp runs the whole loop and keeps
        // its own count of the steps, the units and the barriers, and both arrive at the barrier of a step with the
        // bytes of their own copies
        const bool first_warp = warp == COPY_WARP;
#ifdef K26_TRACE
        if (threadIdx.x == COPY_WARP * 32) K26_MARKF(68);
#endif
        const bool do_a = first_warp, do_b = args.issuers == 2 ? !first_warp : first_warp;
        const bool lane_runs = (do_a || do_b) && (lane == 0 || (K26_LEAN & 2));
        (void)first_warp;
        if (lane_runs && G == 1) {
            // One block computes the tiles. A step is a tile of A in one unit and the tile of B in the units after it.
            // Every step takes args.step_units units, and the items of a block share no steps
            const uint32_t full0 = bar(B_FULL), empty0 = bar(B_EMPTY);
            const uint32_t su = (uint32_t)args.step_units;
            const int ahead = su == 2 ? UNITS / 2 : AHEAD1;
            const uint32_t k_end = (uint32_t)args.num_k * KW;
#if K26_PRIME > 0
            if (K26_EARLY_AT == 2) {
                primed = ask_early<BT>(map_A, map_B, map_B2, map_B1, args, head, smem, bars0, first_warp, lane);
#ifdef K26_TRACE
                if (first_warp && lane == 0) K26_MARK(17);
#endif
            }
            // the early ask took the first `primed` steps
            uint32_t u = (uint32_t)primed * su, j8 = 8u * (uint32_t)primed, kx = 0;
            if (u >= UNITS) u -= UNITS;
            int s = primed;
#else
            uint32_t u = 0, j8 = 0, kx = 0;
            int s = 0;
#endif
            int w = 0;                 // the tensor cores are done with all steps before w
            uint32_t w8 = 0, wpar = 0; // 8 * barrier of step w and the phase of that use
            K26_SUM(t_room);
            // The tile of B comes in one copy. A tile of 256 columns takes one box of map_B1 (32 KB), a narrow tile
            // one box of map_B (16 KB). With BT 0 these maps hold whole groups of 64 columns only, and a tile at the
            // right edge of B comes in boxes of 64 columns of map_B2. k: the first k of the step
            auto copy_b = [&](uint32_t dst, const It &c, uint32_t fb, uint32_t k) {
                const bool wide = c.width == 256;
                const CUtensorMap *const map = wide ? map_B1 : map_B;
                if (BT) {
                    tma_load1(dst, map, (int)k, c.col, fb);
                    return;
                }
                const int groups = wide ? 4 : 2;
                if ((c.col >> 6) + groups <= (wide ? args.b1_chunks : args.b_chunks)) {
                    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
                                 "[%0], [%1, {%5, %2, %3}], [%4];\n" ::"r"(dst),
                                 "l"(map), "r"(k), "r"(c.col >> 6), "r"(fb), "r"(0)
                                 : "memory");
                    return;
                }
                for (int i = 0; i < groups; i++) tma_load1(dst + i * (UNIT / 2), map_B2, c.col + 64 * i, (int)k, fb);
            };
            // One turn of the loop asks for the next nb steps of the item (1 or 2). Measured in a warp of a block:
            // a TMA copy takes about 52 cycles to issue, mbarrier.arrive.expect_tx 44, elect.sync and its branch 36,
            // and the rest of a turn about 120. With one step in a turn a warp asks for a step every 290 cycles,
            // and the tensor cores take 256 for a step of 128 columns, so such steps go two in a turn.
            // At most `ahead` steps are loaded and not yet used: the turn first waits until the tensor cores are done
            // with the step that is `ahead` before its last step. The tensor cores end the steps in order, so the
            // barriers of the steps before that one need no test
            auto turn = [&](const It &cur, const uint32_t bytes, const int nb) {
                K26_FROM(tw);
                const int last = s + nb - 1 - ahead;
                if (last >= w) {
                    while (w < last) {
                        w++;
                        w8 += 8;
                        if (w8 == 8 * STEPS_AHEAD) w8 = 0, wpar ^= 1;
                    }
                    if (K26_POLL & 2) mbar_poll(empty0 + w8, wpar);
                    else mbar_wait(empty0 + w8, wpar);
                    w++;
                    w8 += 8;
                    if (w8 == 8 * STEPS_AHEAD) w8 = 0, wpar ^= 1;
                }
                K26_TO(t_room, tw);
#ifdef K26_TRACE
                if (first_warp && lane == 0 && s == 0) K26_MARKF(69);
#endif
                if (!(K26_LEAN & 2) || elect_one()) {
#ifdef K26_TRACE
                    if (first_warp && s == 0) K26_MARKF(70);
#endif
                    uint32_t uu = u, jj = j8, kk = kx;
#pragma unroll
                    for (int b = 0; b < K26_BATCH; b++) {
                        if (b < nb) {
                            const uint32_t fb = full0 + jj;
                            const uint32_t dst = smem + uu * UNIT;
                            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(fb), "r"(bytes) : "memory");
#ifdef K26_TRACE
                            if (first_warp && s == 0 && b == 0) K26_MARKF(71);
#endif
                            if (do_a) tma_load1(dst, map_A, (int)kk, cur.row, fb);
                            if (do_b) copy_b(dst + UNIT, cur, fb, kk);
#ifdef K26_TRACE
                            if (s == 0 && b == 0) K26_MARKF(first_warp ? 72 : 73);
#endif
                            uu += su;
                            if (uu == UNITS) uu = 0;
                            jj += 8;
                            if (jj == 8 * STEPS_AHEAD) jj = 0;
                            kk += KW;
                            if (kk == k_end) kk = 0;
                        }
                    }
                }
#pragma unroll
                for (int b = 0; b < K26_BATCH; b++) {
                    if (b < nb) {
                        u += su;
                        if (u == UNITS) u = 0;
                        j8 += 8;
                        if (j8 == 8 * STEPS_AHEAD) j8 = 0;
                        kx += KW;
                        if (kx == k_end) kx = 0;
                        s++;
#ifdef K26_TRACE
                        if (first_warp && lane == 0 && s == 1) K26_MARK(17);
                        if (first_warp && lane == 0 && s <= TRACE_STEPS) K26_MARKF(31 + TRACE_STEPS + s);
#endif
                    }
                }
            };
#ifdef K26_TRACE
            if (first_warp && lane == 0) K26_MARKF(1);
#endif
            for (int lo = 0; lo < n_items; lo++) {
                const It cur = item(lo);
                // the bytes of this warp's copies of a step
                const uint32_t bytes = (do_a ? UNIT : 0) + (do_b ? (cur.width == 256 ? 2 * UNIT : UNIT) : 0);
                {
                    uint32_t k = (uint32_t)(cur.k0 + (s - cur.s0));
                    if (k >= (uint32_t)args.num_k) k -= (uint32_t)args.num_k;
                    kx = k * KW;
                }
                if (K26_BATCH == 2 && su == 2)
                    while (s + 1 < cur.e) turn(cur, bytes, 2);
                while (s < cur.e) turn(cur, bytes, 1);
            }
            if (lane == 0) mbar_arrive(bar(B_LOADS_DONE));
#ifdef K26_TRACE
            if (first_warp && lane == 0) {
                K26_MARK(2);
                K26_PUT(6, t_room);
            }
#endif
        }
        if (lane_runs && G == 2) {
            // This thread sets the pace of the steps with one item: the tensor cores take about 514 cycles for such
            // a step, and a thread needs about six cycles for an instruction. Its loop is therefore kept short:
            // running values for the unit, the barrier and k, and a rule for the room in the ring that needs no
            // count of units
            const int A1 = UNITS / 2 < STEPS_AHEAD ? UNITS / 2 : STEPS_AHEAD, A2 = UNITS / 3;
            const uint32_t full0 = in_block0(bar(B_FULL)), empty0 = bar(B_EMPTY);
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
            const CUtensorMap *b_map = map_B, *b_map2 = map_B; // BT 1: the map of the tile of B
            uint32_t bytes1 = 0, bytes2 = 0; // the bytes of this warp's copies of a step with one item and with two
            bool third_is_b = false;
            K26_SUM(t_room);
            // kind 0: a whole tile of B in one copy. kind 1: two boxes of 64 columns. kind 2: one box (a narrow tile)
            auto place_b = [&](const It &c, int &at, int &kind, const CUtensorMap *&map) -> uint32_t {
                if (c.width != 256) {
                    at = c.col + (int)rank * 64, kind = 2, map = map_B2;
                    return UNIT / 2;
                }
                at = c.col + (int)rank * 128, kind = 0, map = map_B;
                if (BT == 0) {
                    if ((at >> 6) + 2 <= args.b_chunks) at >>= 6;
                    else kind = 1;
                }
                return UNIT;
            };
            auto copy_a = [&](uint32_t dst, int row, uint32_t fb, uint32_t k) {
                asm volatile("cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes "
                             "[%0], [%1, {%2, %3}], [%4];\n" ::"r"(dst),
                             "l"(map_A), "r"(k), "r"(row), "r"(fb)
                             : "memory");
            };
            // common: the tile of B is whole and comes in one copy. The loops below have a copy of their own for
            // this case, without a branch on the kind of the tile
            auto copy_b = [&](uint32_t dst, int at, int kind, const CUtensorMap *map, uint32_t fb, const bool common, uint32_t k) {
                if (BT) {
                    asm volatile("cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes "
                                 "[%0], [%1, {%2, %3}], [%4];\n" ::"r"(dst),
                                 "l"(map), "r"(k), "r"(at), "r"(fb)
                                 : "memory");
                } else if (common || kind == 0) {
                    asm volatile("cp.async.bulk.tensor.3d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes "
                                 "[%0], [%1, {%5, %2, %3}], [%4];\n" ::"r"(dst),
                                 "l"(map_B), "r"(k), "r"(at), "r"(fb), "r"(0)
                                 : "memory");
                } else {
                    asm volatile("cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes "
                                 "[%0], [%1, {%2, %3}], [%4];\n" ::"r"(dst),
                                 "l"(map_B2), "r"(at), "r"(k), "r"(fb)
                                 : "memory");
                    if (kind == 1)
                        asm volatile("cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes "
                                     "[%0], [%1, {%2, %3}], [%4];\n" ::"r"(dst + UNIT / 2),
                                     "l"(map_B2), "r"(at + 64), "r"(k), "r"(fb)
                                     : "memory");
                }
            };
            // Asks for the tiles of the next nb steps (1 or 2). First it waits until the tensor cores are done with
            // the step that is `ahead` before the last of them, so that at most ahead steps are loaded and not yet
            // used. The tensor cores end the steps in order, so the barriers of the steps before that one need no test
            auto load = [&](const bool two, int ahead, const bool common, const int nb) {
                K26_FROM(tw);
                const int last = s + nb - 1 - ahead;
                if (last >= w) {
                    while (w < last) {
                        w++;
                        w8 += 8;
                        if (w8 == 8 * STEPS_AHEAD) w8 = 0, wpar ^= 1;
                    }
                    if (K26_POLL & 2) mbar_poll(empty0 + w8, wpar);
                    else mbar_wait(empty0 + w8, wpar);
                    w++;
                    w8 += 8;
                    if (w8 == 8 * STEPS_AHEAD) w8 = 0, wpar ^= 1;
                }
                K26_TO(t_room, tw);
#ifdef K26_TRACE
                if (first_warp && lane == 0 && s == 0) K26_MARKF(69);
#endif
                if (!(K26_LEAN & 2) || elect_one()) {
#ifdef K26_TRACE
                    if (first_warp && s == 0) K26_MARKF(70);
#endif
                    uint32_t uu = u, jj = j8, kk = kx;
#pragma unroll
                    for (int b = 0; b < K26_BATCH; b++) {
                        if (b < nb) {
                            const uint32_t fb = full0 + jj;
                            const uint32_t dst = smem + uu * UNIT;
                            asm volatile("mbarrier.arrive.expect_tx.shared::cluster.b64 _, [%0], %1;\n" ::"r"(fb), "r"(two ? bytes2 : bytes1)
                                         : "memory");
#ifdef K26_TRACE
                            if (first_warp && s == 0 && b == 0) K26_MARKF(71);
#endif
                            if (do_a) copy_a(dst, row_a, fb, kk);
                            if (do_b) copy_b(dst + UNIT, b_at, b_kind, b_map, fb, common, kk);
#ifdef K26_TRACE
                            if (s == 0 && b == 0) K26_MARKF(first_warp ? 72 : 73);
#endif
                            if (two) {
                                // the third tile: the two items lie in the same rows of C and share the tile of A, or
                                // they lie in the same columns and share the tile of B
                                if (third_is_b) {
                                    if (do_b) copy_b(dst + 2 * UNIT, b_at2, b_kind2, b_map2, fb, common, kk);
                                } else if (do_a) copy_a(dst + 2 * UNIT, row_a2, fb, kk);
                            }
                            uu += two ? 3 : 2;
                            if (uu == UNITS) uu = 0;
                            jj += 8;
                            if (jj == 8 * STEPS_AHEAD) jj = 0;
                            kk += KW;
                            if (kk == k_end) kk = 0;
                        }
                    }
                }
#pragma unroll
                for (int b = 0; b < K26_BATCH; b++) {
                    if (b < nb) {
                        u += two ? 3 : 2;
                        if (u == UNITS) u = 0;
                        j8 += 8;
                        if (j8 == 8 * STEPS_AHEAD) j8 = 0;
                        kx += KW;
                        if (kx == k_end) kx = 0;
                        s++;
#ifdef K26_TRACE
                        if (first_warp && lane == 0 && s == 1) K26_MARK(17);
                        if (first_warp && lane == 0 && s <= TRACE_STEPS) K26_MARKF(31 + TRACE_STEPS + s);
#endif
                    }
                }
            };
#ifdef K26_TRACE
            if (first_warp && lane == 0) K26_MARKF(1);
#endif
            It nxt = item(0);
            for (int lo = 0; lo < n_items; lo++) {
                const It cur = nxt;
                int s0n = 1 << 30; // the step at which the next item starts
                row_a = cur.row + (int)rank * ROWS;
                {
                    const uint32_t b = place_b(cur, b_at, b_kind, b_map);
                    bytes1 = (do_a ? UNIT : 0) + (do_b ? b : 0);
                }
                if (lo + 1 < n_items) {
                    nxt = item(lo + 1);
                    s0n = nxt.s0;
                    third_is_b = nxt.row == cur.row;
                    if (third_is_b) {
                        const uint32_t b = place_b(nxt, b_at2, b_kind2, b_map2);
                        bytes2 = bytes1 + (do_b ? b : 0);
                    } else row_a2 = nxt.row + (int)rank * ROWS, bytes2 = bytes1 + (do_a ? UNIT : 0);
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
                    // Deep in the region the steps of a narrow tile go two in a turn: the tensor cores take 256
                    // cycles for such a step
                    const bool pairs = K26_BATCH == 2 && cur.width != 256;
                    if (BT || b_kind == 0) {
                        while (s < end1 && s < head) load(false, ah, true, 1);
                        if (pairs)
                            while (s + 1 < end1) load(false, A1, true, 2);
                        while (s < end1) load(false, A1, true, 1);
                    } else {
                        while (s < end1 && s < head) load(false, ah, false, 1);
                        if (pairs)
                            while (s + 1 < end1) load(false, A1, false, 2);
                        while (s < end1) load(false, A1, false, 1);
                    }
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
                        while (s < cur.e) load(true, s < head ? ah : A2, true, 1);
                    else
                        while (s < cur.e) load(true, s < head ? ah : A2, false, 1);
                }
            }
            if (lane == 0) mbar_arrive(bar(B_LOADS_DONE));
#ifdef K26_TRACE
            if (first_warp && lane == 0) {
                K26_MARK(2);
                K26_PUT(6, t_room);
            }
#endif
        }
    } else if (warp == PRODUCT_WARP) {
        if ((lane == 0 || (K26_LEAN & 1)) && G == 1) {
            // The products of a block that computes tiles by itself: the tile of A is in unit 0 of the step and the
            // tile of B in units 1 and 2. M = 128, and the width of the tile is added for each item
            const uint32_t full0 = bar(B_FULL), empty0 = bar(B_EMPTY);
            const uint64_t da0 = smem_desc(smem, 16, 1024);
            const uint64_t db0 = BT == 0 ? smem_desc(smem + UNIT, KW * 128, 1024) : smem_desc(smem + UNIT, 16, 1024);
            const uint32_t DB = BT == 0 ? 128 : 2;
            const uint32_t idesc0 = (1u << 4) | (1u << 7) | (1u << 10) | (BT == 0 ? 1u << 16 : 0u) | ((uint32_t)(ROWS >> 4) << 24);
            const uint32_t wrap = (uint32_t)UNITS << 10;
            const uint32_t step_o = (uint32_t)args.step_units << 10; // the units of a step in descriptor counts
            uint32_t o = 0, j8 = 0, phase = 0;
            int s = 0;
            K26_SUM(t_data);
            K26_SUM(t_issue);
            for (int lo = 0; lo < n_items; lo++) {
                const It cur = item(lo);
                const uint32_t idesc = idesc0 | ((uint32_t)(cur.width >> 3) << 17);
                const int a = lo & 1;
                const uint32_t tmem_a = a * 256;
                // the write-out warps must have read the item two before this one out of set a
                if (lo >= 2) {
                    mbar_wait(bar(B_TMEM_EMPTY + a), ((lo >> 1) - 1) & 1);
                    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                }
                for (; s < cur.e; s++) {
#ifdef K26_TRACE
                    if (lane == 0 && s == 0) K26_MARKF(74);
#endif
                    K26_FROM(tw);
                    if (K26_POLL & 1) mbar_poll(full0 + j8, phase);
                    else mbar_wait(full0 + j8, phase);
                    K26_TO(t_data, tw);
#ifdef K26_TRACE
                    if (lane == 0 && s == 0) K26_MARK(3);
                    if (lane == 0 && s < TRACE_STEPS) K26_MARKF(32 + s);
#endif
                    K26_FROM(ti);
                    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                    const uint64_t da = da0 + o, db = db0 + o;
                    if (!(K26_LEAN & 1) || elect_one()) {
                        umma1(tmem_a, da, db, idesc, s > cur.s0 ? 1u : 0u);
                        umma1(tmem_a, da + 2, db + DB, idesc, 1u);
                        umma1(tmem_a, da + 4, db + 2 * DB, idesc, 1u);
                        umma1(tmem_a, da + 6, db + 3 * DB, idesc, 1u);
                        umma_commit1(empty0 + j8);
                    }
                    K26_TO(t_issue, ti);
                    o += step_o;
                    if (o == wrap) o = 0;
                    j8 += 8;
                    if (j8 == 8 * STEPS_AHEAD) {
                        j8 = 0;
                        phase ^= 1;
                    }
                }
                // elect.sync names the same lane every time, so the commit follows the products of that lane
                if (!(K26_LEAN & 1) || elect_one()) umma_commit1(bar(B_TMEM_FULL + a));
            }
#ifdef K26_TRACE
            if (lane == 0) {
                K26_MARK(4);
                K26_PUT(11, t_data);
                K26_PUT(22, t_issue);
                K26_PUT(21, (uint32_t)s);
            }
#endif
        }
        if (rank == 0 && (lane == 0 || (K26_LEAN & 1)) && G == 2) {
            // This loop issues the products for both SMs. A product takes the tensor cores 128 cycles, and the
            // thread can run only a little ahead of them. What it does between the last product of a step and the
            // first product of the next must fit in that lead, so the loops are kept short: running offsets and
            // nothing about items inside them
            const uint32_t full0 = bar(B_FULL), empty0 = bar(B_EMPTY);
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
            K26_SUM(t_data);
            K26_SUM(t_issue);
            mbar_wait(bar(B_PEER_READY), 0); // block 1 has its tensor memory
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
                    mbar_wait(bar(B_TMEM_EMPTY + a), ((lo >> 1) - 1) & 1);
                    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                }
                const int end1 = min(cur.e, s0n);
                if (s < end1) {
                    if ((o >> 10) & 1) {
                        o += 1024;
                        if (o == wrap) o = 0;
                    }
                    for (; s < end1; s++) {
#ifdef K26_TRACE
                        if (lane == 0 && s == 0) K26_MARKF(74);
#endif
                        K26_FROM(tw);
                        if (K26_POLL & 1) mbar_poll(full0 + j8, phase);
                        else mbar_wait(full0 + j8, phase);
                        K26_TO(t_data, tw);
#ifdef K26_TRACE
                        if (lane == 0 && s == 0) K26_MARK(3);
                        if (lane == 0 && s < TRACE_STEPS) K26_MARKF(32 + s);
#endif
                        K26_FROM(ti);
                        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                        const uint64_t da = da0 + o, db = db0 + o;
                        if (!(K26_LEAN & 1) || elect_one()) {
                            umma(tmem_a, da, db, idesc_a, s > cur.s0 ? 1u : 0u);
                            umma(tmem_a, da + 2, db + DB, idesc_a, 1u);
                            umma(tmem_a, da + 4, db + 2 * DB, idesc_a, 1u);
                            umma(tmem_a, da + 6, db + 3 * DB, idesc_a, 1u);
                            umma_commit_both(empty0 + j8);
                        }
                        K26_TO(t_issue, ti);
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
                    const uint32_t set_bar = bar(B_TMEM_EMPTY + (a ^ 1)), set_par = (((lo + 1) >> 1) - 1) & 1;
                    const uint32_t uu = o >> 10, r3 = uu - 3 * ((uu * 11) >> 5);
                    if (r3) {
                        o += (3 - r3) << 10;
                        if (o == wrap) o = 0;
                    }
                    const int last = cur.e - 1;
                    for (; s <= last; s++) {
#ifdef K26_TRACE
                        if (lane == 0 && s == 0) K26_MARKF(74);
#endif
                        K26_FROM(tw);
                        if (K26_POLL & 1) mbar_poll(full0 + j8, phase);
                        else mbar_wait(full0 + j8, phase);
                        K26_TO(t_data, tw);
#ifdef K26_TRACE
                        if (lane == 0 && s == 0) K26_MARK(3);
                        if (lane == 0 && s < TRACE_STEPS) K26_MARKF(32 + s);
#endif
                        K26_FROM(ti);
                        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                        const uint64_t da = da0 + o, db = db0 + o, da2 = da + oa2, db2 = db + ob2;
                        // the products of this item come first, so that its sums are done as early as possible
                        if (!(K26_LEAN & 1) || elect_one()) {
                            umma(tmem_a, da, db, idesc_a, s > cur.s0 ? 1u : 0u);
                            umma(tmem_a, da + 2, db + DB, idesc_a, 1u);
                            umma(tmem_a, da + 4, db + 2 * DB, idesc_a, 1u);
                            umma(tmem_a, da + 6, db + 3 * DB, idesc_a, 1u);
                            if (s == last) umma_commit_both(bar(B_TMEM_FULL + a));
                        }
                        if (need_set) {
                            mbar_wait(set_bar, set_par);
                            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                            need_set = false;
                        }
                        if (!(K26_LEAN & 1) || elect_one()) {
                            umma(tmem_b, da2, db2, idesc_b, s > s0n ? 1u : 0u);
                            umma(tmem_b, da2 + 2, db2 + DB, idesc_b, 1u);
                            umma(tmem_b, da2 + 4, db2 + 2 * DB, idesc_b, 1u);
                            umma(tmem_b, da2 + 6, db2 + 3 * DB, idesc_b, 1u);
                            umma_commit_both(empty0 + j8);
                        }
                        K26_TO(t_issue, ti);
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
                    if (!(K26_LEAN & 1) || elect_one()) umma_commit_both(bar(B_TMEM_FULL + a));
                }
            }
#ifdef K26_TRACE
            if (lane == 0) {
                K26_MARK(4);
                K26_PUT(11, t_data);
                K26_PUT(22, t_issue);
                K26_PUT(21, (uint32_t)s);
            }
#endif
        }
        // The tensor memory goes back once the write-out warps of this block have the sums of its last item in
        // registers. The stores of those sums then still run, and the block does not wait for this warp at its end
        __syncwarp();
        mbar_wait(bar(B_TMEM_READ), 0);
        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
        if (G == 2) asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n" ::"r"(0), "r"(TMEM_COLUMNS));
        else asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n" ::"r"(0), "r"(TMEM_COLUMNS));
        if (lane == 0) K26_MARKF(9);
    } else {
        const uint64_t evict_first = l2_evict_first(), evict_normal = l2_evict_normal();
        const bool mark = warp == 0 && lane == 0; // only used by a build with K26_TRACE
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
        // A tile that is zeroed first. Its pieces are the first items of their clusters. A part of the tile is what one
        // write-out warp of one block writes. Each part gets its zeros from one piece, whose warp then sets the flag
        // of the part. The zeros are stored with TMA, and cp.async.bulk.wait_group returns when they are in global
        // memory
        {
            const It z = item(0);
            const int row = z.row + (int)rank * ROWS + r0, col = z.col + c0;
            const int col_end = min(args.N, z.col + z.width);
            if (((z.zero >> warp) & 1) && row < args.M && col < col_end) {
                unsigned int *flag = args.flags + ((z.slot * 2 + rank) * OUT_WARPS + warp);
                // one box of zeros, stored four times
                uint8_t *line = smem_raw + (buf - smem0) + lane * 128;
#pragma unroll
                for (int i = 0; i < 8; i++) *reinterpret_cast<float4 *>(line + 16 * i) = make_float4(0.f, 0.f, 0.f, 0.f);
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                __syncwarp();
                if (lane == 0) {
#pragma unroll
                    for (int b = 0; b < 4; b++)
                        if (col + 32 * b < col_end) tma_store(map_C, col + 32 * b, row, buf, evict_normal);
                    store_wait_done();
                    flag_fence(args.zmode, 1);
                    store_release(flag, args.epoch | 1);
#ifdef K26_TRACE
                    if (mark) K26_MARKF(10);
#endif
                }
                __syncwarp();
            }
        }
        for (int t = 0; t < n_items; t++) {
            const It w = item(t);
            const int row = w.row + (int)rank * ROWS + r0, col = w.col + c0;
            const int a = t & 1, use = t >> 1;
            const bool last = t + 1 == n_items; // the cluster's last item
            // the columns of this warp that lie in the tile and in C end before col_end
            const int col_end = min(args.N, w.col + w.width);
            // Nothing of this warp's part of the tile lies in C if any is false. The same warp of every other piece
            // of the tile sees the same, so no flag is set or waited for
            const bool any = row < args.M && col < col_end;
            unsigned int *flag = args.flags + ((w.slot * 2 + rank) * OUT_WARPS + warp);
            // An adding piece waits until its part of C holds what it adds to: the zeros of a tile that is zeroed first
            // (unless this warp stored them itself), or the sums of the piece that it waits for. want 0: no flag
            const uint32_t want = !any ? 0 : w.zero ? (((w.zero >> warp) & 1) ? 0 : args.epoch | 1) : w.wait ? args.epoch | w.wait : 0;
            const bool adds = w.wait || w.zero; // the sums are added to what C holds
            // lines of C that an adding piece reads again soon may stay in L2 as other lines do
            const uint64_t policy = (w.raise && (args.raise_mode & 2)) ? evict_normal : evict_first;
            const uint32_t full_bar = bar(B_TMEM_FULL + a), par = (uint32_t)(use & 1);
            const uint32_t taddr = (uint32_t)(a * 256 + c0) + ((uint32_t)r0 << 16);
            uint32_t v[128];
            if (last) {
                // The last item. Its stores are what the block ends with: an SM stores about 29.5 bytes in a cycle,
                // the eight warps offer boxes faster than that, and so the block ends about 4,400 cycles after its
                // first store is issued. The way from the sums to that store is therefore kept short. What can be
                // worked out is worked out before the sums are done. Each warp sends its first box by itself, and the
                // other three boxes follow with one fence for all of them.
                // At the end the units of A and B are free, and each of the 32 boxes of the block has 4 KB of its own there
                const int nb = any ? min(4, (col_end - col + 31) >> 5) : 0; // boxes of this warp that lie in C
                const uint32_t src = smem + (uint32_t)(warp * 4) * BOX_BYTES;
                uint8_t *const line = smem_raw + (src - smem0) + lane * 128;
                auto box = [&](int b) {
#pragma unroll
                    for (int i = 0; i < 8; i++)
                        *reinterpret_cast<float4 *>(line + b * BOX_BYTES + ((i ^ (lane & 7)) << 4)) =
                            make_float4(__uint_as_float(v[32 * b + 4 * i]), __uint_as_float(v[32 * b + 4 * i + 1]),
                                        __uint_as_float(v[32 * b + 4 * i + 2]), __uint_as_float(v[32 * b + 4 * i + 3]));
                };
                auto issue = [&](int b) {
                    if (adds) tma_add(map_C, col + 32 * b, row, src + (uint32_t)b * BOX_BYTES, policy);
                    else tma_store(map_C, col + 32 * b, row, src + (uint32_t)b * BOX_BYTES, policy);
                };
                // An adding piece needs its flag before its first add. Lane 0 reads the flag while the tensor cores
                // still work on the item. If the sums are done first, the warp makes its first box ready, and lane 0
                // reads the flag again after that
                bool passed = want == 0;
                if (!passed && lane == 0) {
                    while (!mbar_test(full_bar, par)) {
                        if (load_acquire(flag) == want) {
                            passed = true;
                            flag_fence(args.zmode, 2);
#ifdef K26_TRACE
                            if (mark) K26_MARKF(13);
#endif
                            break;
                        }
                    }
                }
                __syncwarp();
                mbar_wait(full_bar, par);
                __syncwarp();
                asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
#ifdef K26_TRACE
                if (mark) K26_MARK(5);
#endif
                if (nb) {
                    tmem_ld_128(taddr, v);
#ifdef K26_TRACE
                    if (mark) K26_MARKF(18);
#endif
                    box(0);
                    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                    __syncwarp();
#ifdef K26_TRACE
                    if (mark) K26_MARKF(23);
#endif
                    if (lane == 0) {
                        if (!passed) {
                            while (load_acquire(flag) != want) {
                            }
                            flag_fence(args.zmode, 2);
#ifdef K26_TRACE
                            if (mark) K26_MARKF(19);
#endif
                        }
                        issue(0);
#ifdef K26_TRACE
                        if (mark) K26_MARK(20);
#endif
                    }
                }
                // The sums are in registers, and nothing reads the tensor memory of this block after its last item:
                // warp 9 may give it back while the stores run
                asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
                if (lane == 0) mbar_arrive(bar(B_TMEM_READ));
                if (nb > 1) {
#pragma unroll
                    for (int b = 1; b < 4; b++)
                        if (b < nb) box(b);
                    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                    __syncwarp();
                    if (lane == 0) {
#pragma unroll
                        for (int b = 1; b < 4; b++)
                            if (b < nb) issue(b);
                    }
                }
#ifdef K26_TRACE
                if (mark) K26_MARKF(7);
#endif
                // once the sums of this piece are in global memory, tell the pieces that wait for it
                if (w.raise && nb && lane == 0) {
                    store_wait_done();
                    flag_fence(args.zmode, 1);
                    store_release(flag, args.epoch | w.raise);
#ifdef K26_TRACE
                    if (mark) K26_MARKF(10);
#endif
                }
                break;
            }
            // An item before the last
            mbar_wait(full_bar, par);
            __syncwarp();
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
            // the length of a cycle is only needed for the pauses, and the last item has none
            if (t == 0) ns_per_cycle = (float)(timer32() - t_in) / (float)(clock32() - c_in);
            // The sums go into registers at once, and the tensor cores may start the item two after this one in set a
            if (any) tmem_ld_128(taddr, v);
            if (t + 2 < n_items) {
                asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
                if (lane == 0) {
                    if (G == 2) mbar_arrive_block0(bar(B_TMEM_EMPTY + a));
                    else mbar_arrive(bar(B_TMEM_EMPTY + a));
                }
            }
            if (!any) continue;
            // the flag is read when the sums are in registers
            if (want) {
                if (lane == 0) {
                    while (load_acquire(flag) != want) {
                    }
                    flag_fence(args.zmode, 2);
                }
                __syncwarp();
            }
            // The stores of an item are spread out in time, which keeps them out of the way of the copies. The second
            // to last item often ends while the last item runs alone. Those steps need all that an SM can copy, and
            // every store then delays them, so some of its boxes wait until the copy thread has asked for all tiles.
            // A piece that other pieces wait for does not wait: its flag would be raised late
            const int first_late = (args.defer && t + 2 == n_items && !w.raise) ? 4 - min(args.defer, 4) : 4; // the first box that waits
            const bool paced = !(w.raise && (args.raise_mode & 1));
            if (paced && first_late > 0 && warp && args.stagger) __nanosleep((uint32_t)((float)(args.stagger * warp) * ns_per_cycle));
            uint8_t *const line = smem_raw + (buf - smem0) + lane * 128;
#pragma unroll
            for (int b = 0; b < 4; b++) {
                if (b == first_late) {
                    mbar_wait(bar(B_LOADS_DONE), 0);
                    __syncwarp();
                }
                const bool in_c = col + 32 * b < col_end; // TMA would drop a box outside C anyway
                // the buffer is free again when TMA has read the box before this one
                if (lane == 0) store_wait();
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
                        if (adds) tma_add(map_C, col + 32 * b, row, buf, policy);
                        else tma_store(map_C, col + 32 * b, row, buf, policy);
                    }
                    if (paced && in_c && b + 1 < first_late && args.pace) __nanosleep((uint32_t)((float)args.pace * ns_per_cycle));
                }
            }
            // once the sums of this piece are in global memory, tell the pieces that wait for it
            if (w.raise && lane == 0) {
                store_wait_done();
                flag_fence(args.zmode, 1);
                store_release(flag, args.epoch | w.raise);
            }
        }
        // the buffers must stay until TMA has read the last box. The warp is then done: a block has no barrier at its end
        if (lane == 0) store_wait();
#ifdef K26_TRACE
        if (mark) K26_MARK(8);
        if (lane == 0) args.trace[(size_t)blockIdx.x * TRACE_WORDS + TRACE_END + warp] = timer32();
#endif
    }
}

// map_B: BT 0: B as [group of 64 columns][row][column in the group], copied in boxes of 2 groups x 64 rows, so one
//              instruction brings 64 k x 128 columns. BT 1: B as N x K, copied in boxes of 128 rows x 64.
// map_B2: BT 0: B as K x N in boxes of 64 x 64, for tiles at the right edge of B and for narrow tiles.
//         BT 1: B as N x K in boxes of 64 x 64, for narrow tiles.
template <int BT>
__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(THREADS)
gemm(const __grid_constant__ CUtensorMap map_A, const __grid_constant__ CUtensorMap map_B, const __grid_constant__ CUtensorMap map_B2,
     const __grid_constant__ CUtensorMap map_C, const __grid_constant__ Heads heads, const Args args) {
    run<BT, 2>(&map_A, &map_B, &map_B2, &map_B, &map_C, &heads, args);
}
// The same for blocks that compute tiles of 128 rows by themselves. map_B1 brings a whole tile of B of 256 columns in
// one copy: BT 0: boxes of 4 groups x 64 rows. BT 1: boxes of 256 rows x 64
template <int BT>
__global__ void __launch_bounds__(THREADS)
gemm1(const __grid_constant__ CUtensorMap map_A, const __grid_constant__ CUtensorMap map_B, const __grid_constant__ CUtensorMap map_B2,
      const __grid_constant__ CUtensorMap map_B1, const __grid_constant__ CUtensorMap map_C, const __grid_constant__ Heads heads,
      const Args args) {
    run<BT, 1>(&map_A, &map_B, &map_B2, &map_B1, &map_C, &heads, args);
}

// ---- the host side
// How to call the kernel:
//
//     k26::Options o;
//     o.groups = k26::l2_groups(k26::device_clusters()); // optional, once for a device: see l2_groups below
//     k26::Gemm g;
//     std::string why;
//     if (!k26::gemm_init(g, M, N, K, bt, o, &why)) { /* the sizes are not supported: why says which rule */ }
//     const k26::Maps maps = k26::make_maps(A, B, C, M, N, K, bt); // for these three buffers
//     k26::gemm_launch(g, maps, stream);                           // as often as needed, one launch at a time
//     k26::gemm_free(g);
//
// A Gemm belongs to one size and one layout of B. make_plan with its check takes the host 0.05 ms for C of
// 4096 x 4096 and up to 2 ms for the largest sizes in the bench (16,384 tiles), and the plan takes 100 to 260 KB on
// the device. The maps belong to the addresses of A, B and C.
struct Maps {
    CUtensorMap a, b, b2, c;
    int b_chunks = 0; // layout K x N: groups of 64 columns of B that map b holds. 0: every tile takes boxes of map b2
    CUtensorMap b1;   // for blocks that compute tiles by themselves: a whole tile of B (256 columns) in one copy
    int b1_chunks = 0; // layout K x N: groups of 64 columns of B that map b1 holds. 0: such tiles take boxes of map b2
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
        fprintf(stderr, "k26: cuTensorMapEncodeTiled failed with %d (rows %zu cols %zu)\n", (int)r, rows, cols);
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
        m.b1 = map_2d(B, bf, N, K, 256, KW);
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
        // the same with boxes of 4 groups: 64 k x 256 columns in one copy
        cuuint32_t box4[3] = {64, 64, 4};
        m.b1 = m.b2;
        if (N >= 256 && cuTensorMapEncodeTiled(&m.b1, bf, 3, (void *)B, dims, strides, box4, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                                               CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS)
            m.b1_chunks = N / 64;
        else m.b1 = m.b2;
    }
    return m;
}

// A plan on the device, for one size of C and one layout of B. It can be used for any A, B and C of that size,
// by one launch at a time (the flags of the cut tiles belong to the launch)
struct Gemm {
    Plan plan;
    int bt = 0, blocks = 0;
    int per = 2; // blocks that compute a tile together: 2 launches gemm, 1 launches gemm1
    Heads heads{}; // the first item of every cluster, passed with every launch
    uint32_t *d_plan = nullptr;
    unsigned int *d_flags = nullptr;
    Args args{};
    uint32_t launches = 0;
};

inline int device_sms() {
    int dev = 0, sms = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
    return sms;
}
inline int device_clusters() { return device_sms() / 2; }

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
    if (p.clusters > HEAD_CLUSTERS) return fail("the plan has more clusters than the kernel's arguments hold (HEAD_CLUSTERS)");
    g.bt = bt;
    g.per = p.per();
    int top = 0;
    for (int c = 0; c < p.clusters; c++)
        if (!p.c[c].empty()) top = c + 1;
    g.blocks = g.per * top;
    const std::vector<uint32_t> w = p.words();
    // the first item of every cluster goes into the arguments of the kernel
    g.heads = Heads{};
    for (int c = 0; c < p.clusters; c++) {
        if (p.c[c].empty()) continue;
        const uint32_t *r = w.data() + (size_t)p.stride() * c + 4;
        for (int j = 0; j < ITEM_WORDS; j++) g.heads.w[c][j] = r[j];
        if (p.c[c].size() > 1) g.heads.w[c][1] |= 1u << 30;
    }
    const size_t flags = (size_t)std::max(1, p.slots) * FLAGS_PER_TILE;
    if (cudaMalloc(&g.d_plan, w.size() * 4) != cudaSuccess || cudaMalloc(&g.d_flags, flags * 4) != cudaSuccess) return fail("cudaMalloc");
    if (cudaMemcpy(g.d_plan, w.data(), w.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess || cudaMemset(g.d_flags, 0, flags * 4) != cudaSuccess)
        return fail("copy of the plan");
    static bool attr[4] = {false, false, false, false};
    const int which = (g.per == 1 ? 2 : 0) + (bt ? 1 : 0);
    if (!attr[which]) {
        const cudaFuncAttribute a = cudaFuncAttributeMaxDynamicSharedMemorySize;
        const cudaError_t e = which == 0   ? cudaFuncSetAttribute(gemm<0>, a, SMEM_BYTES)
                              : which == 1 ? cudaFuncSetAttribute(gemm<1>, a, SMEM_BYTES)
                              : which == 2 ? cudaFuncSetAttribute(gemm1<0>, a, SMEM_BYTES)
                                           : cudaFuncSetAttribute(gemm1<1>, a, SMEM_BYTES);
        if (e != cudaSuccess) return fail("shared memory size");
        attr[which] = true;
    }
    // The write-out of an item is spread over about half of the time until the next item of the cluster is done,
    // which is about 514 cycles for each k step. With 64 k steps and more these are the pauses of kernel 24.
    // A block that computes tiles by itself copies half as much again for a step, so its steps take that much longer
    const int budget = (g.per == 1 ? 385 : 257) * p.num_k;
    g.args = Args{};
    g.args.plan = g.d_plan, g.args.flags = g.d_flags, g.args.trace = nullptr;
    g.args.M = p.M, g.args.N = p.N, g.args.num_k = p.num_k, g.args.stride = p.stride(), g.args.b_chunks = 0, g.args.b1_chunks = 0;
    g.args.stagger = std::min(320, budget / 14), g.args.pace = std::min(1300, budget / 6), g.args.defer = 2;
    g.args.raise_mode = 0, g.args.zmode = 0;
    g.args.step_units = g.per == 1 && p.tile_cols == 128 ? 2 : 3;
    g.args.issuers = 2;
    g.launches = 0;
    return true;
}

// Makes the plan and copies it to the device. o.clusters 0 (the default): one cluster for every two SMs of the device,
// or one block for every SM if the blocks compute tiles by themselves (see choose_shape in plan26.h).
// Returns false, with the reason in why, if the sizes are not supported or the plan breaks a rule
inline bool gemm_init(Gemm &g, int M, int N, int K, int bt, Options o, std::string *why) {
    if (o.sms <= 0) o.sms = device_sms();
    // The shape of the tiles is fixed here, so that the plan and the lists of clusters agree on it
    const Shape shape = choose_shape(M, N, o);
    o.single = shape.single ? 1 : 0, o.tile_cols = shape.tile_cols;
    // The lists of l2_groups name clusters of two blocks. Blocks that work alone get no lists: their plans have at
    // most one tile for a block or at most 128 rows of A, and the halves of L2 were not measured for them
    if (shape.single) o.groups.clear();
    if (!make_plan(M, N, K, o, g.plan, why)) return false;
    return gemm_upload(g, bt, why);
}

inline void gemm_launch(Gemm &g, const Maps &m, cudaStream_t stream = 0) {
    g.args.epoch = ++g.launches << 4;
    g.args.b_chunks = m.b_chunks, g.args.b1_chunks = m.b1_chunks;
    if (g.per == 1) {
        if (g.bt) gemm1<1><<<g.blocks, THREADS, SMEM_BYTES, stream>>>(m.a, m.b, m.b2, m.b1, m.c, g.heads, g.args);
        else gemm1<0><<<g.blocks, THREADS, SMEM_BYTES, stream>>>(m.a, m.b, m.b2, m.b1, m.c, g.heads, g.args);
        return;
    }
    if (g.bt) gemm<1><<<g.blocks, THREADS, SMEM_BYTES, stream>>>(m.a, m.b, m.b2, m.c, g.heads, g.args);
    else gemm<0><<<g.blocks, THREADS, SMEM_BYTES, stream>>>(m.a, m.b, m.b2, m.c, g.heads, g.args);
}

inline void gemm_free(Gemm &g) {
    if (g.d_plan) cudaFree(g.d_plan);
    if (g.d_flags) cudaFree(g.d_flags);
    g.d_plan = nullptr, g.d_flags = nullptr;
}

} // namespace k26
