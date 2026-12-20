#pragma once

// Kernel 24 for 4096 cubed on the 148 SMs of a B200: the machinery of kernel 23, but the host decides
// what every cluster does. The host passes a plan: for each cluster a short list of items. An item is a
// 256 x 256 tile of C (or a piece of one along k) with the step of the cluster's stream at which it starts.
//
// The cluster runs one stream of steps. In step s it loads one tile of A (128 x 64 per block) and one tile
// of B (64 x 128 per block) for each item that is active in s. Item i uses the sums of set i % 2 in tensor
// memory. Two items that follow each other may overlap in time. They must then lie in the same 256 rows of C,
// so that one tile of A serves both, and they must use the same k in every shared step. A whole tile may
// start at any k and wraps around after k = 63.
//
// Rules for a plan (k24_check checks them on the host):
//   items start in the order of the list and finish in the order of the list,
//   every step has one or two active items, and two only for items i and i + 1,
//   items i and i + 2 share a set, so item i + 2 starts after item i has finished.
//
// Shared memory holds U units of 16 KB in a ring. A step with one item takes two units (A, B) and a step
// with two items takes three (A, B, B). Steps of one item start at an even unit and steps of two items at a
// multiple of three, so the tiles of a step never wrap around the end of the ring. At most K24_NB steps are
// loaded ahead of the tensor cores. With 12 units that is six steps of one item, as in kernel 23, or four
// steps of two items.
//
// A block has 10 warps. Warps 0 to 7 write the sums out: when an item is done, each of them reads its 32 rows
// x 128 columns of the set into registers at once (a whole set takes about 160 cycles), and the set goes back
// to the tensor cores. The warps then store their four boxes of 32 x 32 from the registers. Lane 0 of warp 8
// issues the copies of A and B, and lane 0 of warp 9 of block 0 issues the products.
#include "bf16gemm_23.cuh"

#include "plan24.h"
#include "tmem_gen.h"

#define K24_UNIT 16384 // bytes of a tile of A or of B in one block
#define K24_NB 6       // most steps that are loaded and not yet used: one pair of barriers each
#define K24_TRACE 2048
#define K24_TRACE_ITEM 1100 // where the readings of the product thread for each item start in the trace of a block // numbers of the trace of one block
#define K24_NT 320     // threads of a block
#define K24_WOW 8      // warps that write the sums out
#define K24_TMA_WARP 8
#define K24_MMA_WARP 9
#define K24_FLAGS (256 * 2 * K24_WOW) // one flag for each tile, block of the pair and write-out warp

static_assert(A_BYTES == K24_UNIT && B_BYTES == K24_UNIT, "a tile of A and a tile of B fill one unit each");

// the cycle counter of this SM
__device__ __forceinline__ uint32_t clock32() {
    uint32_t r;
    asm volatile("mov.u32 %0, %%clock;" : "=r"(r));
    return r;
}

// nanoseconds, the same timer on every SM
__device__ __forceinline__ uint32_t timer32() {
    uint64_t r;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(r));
    return (uint32_t)r;
}

// mbar_wait with a time hint: the thread sleeps until an event on a barrier of its block, or for ns nanoseconds
__device__ __forceinline__ void mbar_wait_sleep(uint32_t bar, uint32_t parity, uint32_t ns) {
    uint32_t done = 0;
    while (!done) {
        asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}\n"
                     : "=r"(done)
                     : "r"(bar), "r"(parity), "r"(ns)
                     : "memory");
    }
}

// mbar_wait with a look that does not block first. Alone such a look takes 18 cycles where the first round of
// mbar_wait takes 66, but between products it is the slower of the two (268 against 206 cycles), so the kernel
// does not use it
__device__ __forceinline__ void mbar_wait_fast(uint32_t bar, uint32_t parity) {
    uint32_t done;
    asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(done)
                 : "r"(bar), "r"(parity)
                 : "memory");
    if (!done)
        mbar_wait(bar, parity);
}

template <int U> constexpr int k24_smem_bytes() { return U * K24_UNIT + K24_WOW * C_BYTES + 1024; }

// NBA: most items in a step (1 or 2). DBG 1 adds the trace and the switches of dbg, added up:
// 1 writes the trace, 2 skips the loads of A and B, 4 skips the stores to C, 8 loads only the first K24_NB steps
// (the products then run on those tiles again and again), 16 issues no products.
// DBG 2 adds only the light trace (dbg 1): a few clock readings for every item and none for a step. The full trace
// makes a launch 7 to 9% longer, and the light one is meant to leave the time as it is.
// opt, added up: 1 a storing piece is written out without stagger and pauses, 2 the same for an adding piece,
// 8 the boxes of the cluster's last item go out one by one as they are read from tensor memory, as in kernel 23,
// 16 * n: the last n boxes (of four) of each warp of the cluster's second to last item wait until the copy thread
// has asked for all tiles, 128: stagger_ns and pace_ns are cycles of the SM's clock and not nanoseconds.
// HINT: 1 the copies of A with a k step below ka and the copies of B with a k step below kb tell L2 to drop their
// lines last (ka = bits 8 to 14 of opt, kb = bits 15 to 21), 0 no copy carries a hint
template <int U, int NBA, int DBG, int HINT = 0>
__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(K24_NT)
bf16gemm_24(const __grid_constant__ CUtensorMap map_A, const __grid_constant__ CUtensorMap map_B,
            const __grid_constant__ CUtensorMap map_C, unsigned int *flags, const __grid_constant__ Plan24 plan, int stagger_ns,
            int pace_ns, int units, uint32_t *trace, int dbg, int opt) {
    static_assert(U * K24_UNIT >= 32 * C_BYTES, "the last write-out puts its 32 boxes in the units of A and B");
    static_assert(U <= 15 && (NBA == 1 || NBA == 2), "sizes of steps are kept in 4 bits");
    extern __shared__ uint8_t smem_raw[];
    // the same offsets in both blocks. Only block 0's full and tmem_empty are used
    __shared__ __align__(8) uint64_t full[K24_NB];  // full[j]: the tiles of a step have arrived in both blocks
    __shared__ __align__(8) uint64_t empty[K24_NB]; // empty[j]: the tensor cores are done with the tiles of a step
    __shared__ __align__(8) uint64_t tmem_full[2];  // tmem_full[a]: the sums in set a are done
    __shared__ __align__(8) uint64_t tmem_empty[2]; // tmem_empty[a]: warps 0 to 7 of both blocks have read set a
    __shared__ __align__(8) uint64_t loads_done;    // this block's copy thread has asked for all its tiles
    __shared__ uint32_t tmem_base;

    uint32_t smem = ((uint32_t)__cvta_generic_to_shared(smem_raw) + 1023) & ~1023u;
    auto addr = [&](uint64_t *p) { return (uint32_t)__cvta_generic_to_shared(p); };

    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    uint32_t rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(rank));
    const int cluster = blockIdx.x / 2;
    // The words of the plan are read here, where all threads of the block still run the same code. Read after the
    // first branch on the warp, the compiler no longer keeps what the product thread derives from them in the
    // registers that a warp shares, and every product then costs it eleven more instructions
    const uint32_t *my = plan.c[cluster].item;
    const int n_items = plan.c[cluster].n;
    const bool tracing = DBG && (dbg & 1);      // the light trace
    const bool fine = DBG == 1 && (dbg & 1);    // and the readings of every step
    uint32_t *tr = trace + (DBG ? blockIdx.x * K24_TRACE : 0);
    if (tracing && threadIdx.x == 0) {
        tr[6] = tr[5]; // when the launch before this one ended in this block
        tr[4] = timer32();
        tr[0] = clock32();
    }

    if (threadIdx.x == 0) {
        for (int s = 0; s < K24_NB; s++) {
            mbar_init(addr(&full[s]), 2); // one arrival from the copy thread of each block
            mbar_init(addr(&empty[s]), 1);
        }
        for (int a = 0; a < 2; a++) {
            mbar_init(addr(&tmem_full[a]), 1);
            mbar_init(addr(&tmem_empty[a]), 2 * K24_WOW); // one arrival from each write-out warp of both blocks
        }
        mbar_init(addr(&loads_done), 1);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    cluster_sync();
    if (tracing && threadIdx.x == 0)
        tr[1] = clock32();
    if (warp == K24_MMA_WARP) {
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;\n" ::"r"(
                         (uint32_t)__cvta_generic_to_shared(&tmem_base)),
                     "r"(TMEM_COLS));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;\n");
    }
    static_assert(TMEM_COLS == 512, "the whole tensor memory is allocated, so it starts at column 0");
    uint32_t tmem_d = 0;

    if (warp == K24_TMA_WARP) {
        if (lane == 0) {
            // This thread sets the pace of the steps with one item: the tensor cores take 514 cycles for such a step,
            // and a thread needs about six cycles for an instruction. Its loop is therefore kept short: running
            // values for the unit, the barrier and k, and a rule for the room in the ring that needs no count of
            // units. (With a count of units the loop had 85 instructions and steps of one item fell behind the
            // tensor cores; kernel 23's loop has 49.)
            const bool noload = DBG && (dbg & 2), prefill = DBG && (dbg & 8);
            const uint32_t nu = DBG ? (uint32_t)units : (uint32_t)U; // units of the ring
            // steps of one item (two units) and of two items (three units) that the ring and the barriers hold
            const int A1 = (int)(nu / 2) < K24_NB ? (int)(nu / 2) : K24_NB, A2 = (int)(nu / 3);
            const uint32_t full0 = in_block0(addr(&full[0])), empty0 = addr(&empty[0]);
            // HINT 1: a copy of A with a k step below ka, or of B with a k step below kb, tells L2 to drop its lines
            // last. Only so many lines can be marked as L2 sets aside for them (cudaLimitPersistingL2CacheSize), so
            // the host picks ka and kb to fit. The other copies, and all copies of HINT 0, carry no hint
            uint64_t keep = 0;
            if (HINT) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(keep));
            const int ka = HINT ? (opt >> 8) & 127 : 0, kb = HINT ? (opt >> 15) & 127 : 0;
            uint32_t u = 0;            // the next free unit
            uint32_t j8 = 0;           // 8 * barrier of the next step
            int w = 0;                 // the tensor cores are done with all steps before w
            uint32_t w8 = 0, wpar = 0; // 8 * barrier of step w and the phase of that use
            // A region is a run of steps of the same size. change: the first step of this region, before: of the one before
            int change = -(1 << 20), before = -(1 << 20), size_now = 0;
            uint32_t t_prev = 0;
            int s = 0;
            // Asks for the tiles of step s: one tile of A and one of B for item c, and one more tile for n2 if it is
            // active too. First it waits until the tensor cores are done with step s - ahead, so that at most ahead
            // steps are loaded and not yet used
            auto load = [&](const It24 &c, const It24 *n2, int row_a, int col_b, int ahead) {
                while (w + ahead <= s) {
                    mbar_wait(empty0 + w8, wpar);
                    w++;
                    w8 += 8;
                    if (w8 == 8 * K24_NB) {
                        w8 = 0;
                        wpar ^= 1;
                    }
                }
                const uint32_t t_wait = fine ? clock32() : 0;
                const uint32_t size = n2 ? 3 : 2;
                const int k = (c.k0 + s - c.s0) & 63;
                const uint32_t fb = full0 + j8;
                const uint32_t dst = smem + u * K24_UNIT;
                if (!noload && !(prefill && s >= K24_NB)) {
                    asm volatile("mbarrier.arrive.expect_tx.shared::cluster.b64 _, [%0], %1;\n" ::"r"(fb), "r"(size * K24_UNIT)
                                 : "memory");
                    if (HINT && k < ka)
                        asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2"
                                     ".L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;\n" ::"r"(dst),
                                     "l"(&map_A), "r"(k * BK), "r"(row_a), "r"(fb), "l"(keep)
                                     : "memory");
                    else
                        asm volatile("cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes "
                                     "[%0], [%1, {%2, %3}], [%4];\n" ::"r"(dst),
                                     "l"(&map_A), "r"(k * BK), "r"(row_a), "r"(fb)
                                     : "memory");
                    if (HINT && k < kb)
                        asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2"
                                     ".L2::cache_hint [%0], [%1, {%5, %2, %3}], [%4], %6;\n" ::"r"(dst + K24_UNIT),
                                     "l"(&map_B), "r"(k * BK), "r"(col_b), "r"(fb), "r"(0), "l"(keep)
                                     : "memory");
                    else
                        asm volatile("cp.async.bulk.tensor.3d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes "
                                     "[%0], [%1, {%5, %2, %3}], [%4];\n" ::"r"(dst + K24_UNIT),
                                     "l"(&map_B), "r"(k * BK), "r"(col_b), "r"(fb), "r"(0)
                                     : "memory");
                    // the third tile: the two items lie in the same rows of C and share the tile of A, or they lie
                    // in the same columns and share the tile of B
                    if (n2 && n2->row == c.row) {
                        if (HINT && k < kb)
                            asm volatile(
                                "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2"
                                ".L2::cache_hint [%0], [%1, {%5, %2, %3}], [%4], %6;\n" ::"r"(dst + 2 * K24_UNIT),
                                "l"(&map_B), "r"(k * BK), "r"((n2->col + (int)rank * BN_HALF) / 64), "r"(fb), "r"(0), "l"(keep)
                                : "memory");
                        else
                            asm volatile(
                                "cp.async.bulk.tensor.3d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes "
                                "[%0], [%1, {%5, %2, %3}], [%4];\n" ::"r"(dst + 2 * K24_UNIT),
                                "l"(&map_B), "r"(k * BK), "r"((n2->col + (int)rank * BN_HALF) / 64), "r"(fb), "r"(0)
                                : "memory");
                    } else if (n2) {
                        if (HINT && k < ka)
                            asm volatile(
                                "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.cta_group::2"
                                ".L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;\n" ::"r"(dst + 2 * K24_UNIT),
                                "l"(&map_A), "r"(k * BK), "r"(n2->row + (int)rank * BM), "r"(fb), "l"(keep)
                                : "memory");
                        else
                            asm volatile(
                                "cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes "
                                "[%0], [%1, {%2, %3}], [%4];\n" ::"r"(dst + 2 * K24_UNIT),
                                "l"(&map_A), "r"(k * BK), "r"(n2->row + (int)rank * BM), "r"(fb)
                                : "memory");
                    }
                } else
                    asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];\n" ::"r"(fb) : "memory");
                if (fine) {
                    tr[576 + 2 * s] = t_wait - t_prev; // cycles that the thread waited for room
                    t_prev = clock32();
                    tr[577 + 2 * s] = t_prev; // the copies of the step are issued
                }
                u += size;
                if (u == nu)
                    u = 0;
                j8 += 8;
                if (j8 == 8 * K24_NB)
                    j8 = 0;
                s++;
            };
            if (fine)
                t_prev = clock32();
            for (int lo = 0; lo < n_items; lo++) {
                const It24 cur = k24_item(my[lo]);
                It24 nxt = cur;
                int s0n = 1 << 30; // the step at which the next item starts
                if (lo + 1 < n_items) {
                    nxt = k24_item(my[lo + 1]);
                    s0n = nxt.s0;
                }
                const int row_a = cur.row + (int)rank * BM, col_b = (cur.col + (int)rank * BN_HALF) / 64;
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
                            ah = change - before >= K24_NB ? min(A2, A1) : 1;
                        }
                        size_now = 2;
                        u += u & 1; // steps of one item start at an even unit
                        if (u == nu)
                            u = 0;
                    } else if (s < change + A1)
                        ah = change - before >= K24_NB ? min(A2, A1) : 1;
                    const int head = change + A1;
                    while (s < end1)
                        load(cur, nullptr, row_a, col_b, s < head ? ah : A1);
                }
                if (NBA == 2 && s < cur.e) {
                    int ah = A2;
                    if (size_now != 3) {
                        if (size_now) {
                            before = change;
                            change = s;
                            ah = change - before >= K24_NB ? max(A2 - 1, 1) : 1;
                        }
                        size_now = 3;
                        const uint32_t r3 = u - 3 * ((u * 11) >> 5); // u % 3 for u < 12
                        u += r3 ? 3 - r3 : 0; // steps of two items start at a multiple of three
                        if (u >= nu)
                            u -= nu;
                    } else if (s < change + A2)
                        ah = change - before >= K24_NB ? max(A2 - 1, 1) : 1;
                    const int head = change + A2;
                    while (s < cur.e)
                        load(cur, &nxt, row_a, col_b, s < head ? ah : A2);
                }
            }
            asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(addr(&loads_done)) : "memory");
        }
    } else if (warp == K24_MMA_WARP) {
        if (rank == 0 && lane == 0) {
            // This loop issues the products for both SMs. A product takes the tensor cores 128 cycles, and the
            // thread can run only a little ahead of them. What it does between the last product of a step and the
            // first product of the next must fit in that lead, so the loops are kept short: running offsets, a
            // look at the barrier that does not block, and nothing about items inside them
            const uint32_t full0 = addr(&full[0]), empty0 = addr(&empty[0]);
            // descriptors of a tile of A in unit 0 and of a tile of B in unit 1. They count in 16 bytes
            const uint64_t da0 = smem_desc(smem, 16, 1024), db0 = smem_desc(smem + K24_UNIT, BK * 128, 1024);
            const uint32_t idesc = IDESC | ((uint32_t)(BN >> 3) << 17);
            const uint32_t wrap = (uint32_t)units << 10; // the ring in descriptor counts: 1024 for a unit
            const bool noprod = DBG && (dbg & 16);
            uint32_t o = 0;             // the first unit of the step, in descriptor counts
            uint32_t j8 = 0, phase = 0; // 8 * barrier of the step, and its phase
            uint32_t *tp = tr + 64;
            uint32_t *tm = tr + K24_TRACE_ITEM; // for item i: [2i] cycles waited for its set, [2i + 1] its last products issued
            uint32_t ti = 0;
            int s = 0;
            if (tracing)
                tr[3] = clock32();
            for (int lo = 0; lo < n_items; lo++) {
                const It24 cur = k24_item(my[lo]);
                int s0n = 1 << 30;
                // In a step of two items the tiles are in units 0, 1 and 2 of the step. Items in the same rows of C
                // share the tile of A in unit 0, and the second item has its tile of B in unit 2. Items in the same
                // columns share the tile of B in unit 1, and the second item has its tile of A in unit 2
                uint32_t oa2 = 0, ob2 = 1024;
                if (lo + 1 < n_items) {
                    const It24 nx = k24_item(my[lo + 1]);
                    s0n = nx.s0;
                    if (nx.row != cur.row) {
                        oa2 = 2048;
                        ob2 = 0;
                    }
                }
                const int a = lo & 1;
                const uint32_t tmem_a = tmem_d + a * BN, tmem_b = tmem_d + (a ^ 1) * BN;
                // an item that starts here: the write-out warps of both blocks must have read its set out.
                // Set a is used by items a, a + 2, ..., so item lo is its (lo / 2)-th use
                if (s == cur.s0 && lo >= 2) {
                    const uint32_t t0 = tracing ? clock32() : 0;
                    mbar_wait(addr(&tmem_empty[a]), ((lo >> 1) - 1) & 1);
                    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                    if (tracing)
                        tm[2 * lo] = clock32() - t0;
                }
                const int end1 = min(cur.e, s0n);
                if (s < end1) {
                    if ((o >> 10) & 1) {
                        o += 1024;
                        if (o == wrap)
                            o = 0;
                    }
                    for (; s < end1; s++) {
                        mbar_wait(full0 + j8, phase);
                        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                        const uint32_t tf = fine ? clock32() : 0;
                        const uint64_t da = da0 + o, db = db0 + o;
                        if (!noprod)
                            umma(tmem_a, da, db, idesc, s > cur.s0 ? 1u : 0u);
                        if (fine) {
                            tp[2 * s] = tf;
                            tp[2 * s - 1] = ti;
                        }
                        if (!noprod) {
                            umma(tmem_a, da + 2, db + 128, idesc, 1u);
                            umma(tmem_a, da + 4, db + 256, idesc, 1u);
                            umma(tmem_a, da + 6, db + 384, idesc, 1u);
                        }
                        umma_commit_both(empty0 + j8);
                        if (fine)
                            ti = clock32();
                        o += 2048;
                        if (o == wrap)
                            o = 0;
                        j8 += 8;
                        if (j8 == 8 * K24_NB) {
                            j8 = 0;
                            phase ^= 1;
                        }
                    }
                }
                if (NBA == 2 && s < cur.e) {
                    // The next item starts in this step, in the other set, which the item before this one used.
                    // The write-out warps read that set out while the four products of this item run, so the
                    // thread asks for it only after it has issued them
                    bool need_set = lo >= 1;
                    const uint32_t set_bar = addr(&tmem_empty[a ^ 1]), set_par = (((lo + 1) >> 1) - 1) & 1;
                    const uint32_t uu = o >> 10, r3 = uu - 3 * ((uu * 11) >> 5);
                    if (r3) {
                        o += (3 - r3) << 10;
                        if (o == wrap)
                            o = 0;
                    }
                    const int last = cur.e - 1;
                    for (; s <= last; s++) {
                        mbar_wait(full0 + j8, phase);
                        asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                        const uint32_t tf = fine ? clock32() : 0;
                        const uint64_t da = da0 + o, db = db0 + o, da2 = da + oa2, db2 = db + ob2;
                        // the products of this item come first, so that its sums are done as early as possible
                        if (!noprod)
                            umma(tmem_a, da, db, idesc, s > cur.s0 ? 1u : 0u);
                        if (fine) {
                            tp[2 * s] = tf;
                            tp[2 * s - 1] = ti;
                        }
                        if (!noprod) {
                            umma(tmem_a, da + 2, db + 128, idesc, 1u);
                            umma(tmem_a, da + 4, db + 256, idesc, 1u);
                            umma(tmem_a, da + 6, db + 384, idesc, 1u);
                        }
                        if (s == last) {
                            umma_commit_both(addr(&tmem_full[a]));
                            if (tracing)
                                tm[2 * lo + 1] = clock32();
                        }
                        if (need_set) {
                            const uint32_t t0 = tracing ? clock32() : 0;
                            mbar_wait(set_bar, set_par);
                            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                            need_set = false;
                            if (tracing)
                                tm[2 * lo + 2] = clock32() - t0;
                        }
                        if (!noprod) {
                            umma(tmem_b, da2, db2, idesc, s > s0n ? 1u : 0u);
                            umma(tmem_b, da2 + 2, db2 + 128, idesc, 1u);
                            umma(tmem_b, da2 + 4, db2 + 256, idesc, 1u);
                            umma(tmem_b, da2 + 6, db2 + 384, idesc, 1u);
                        }
                        umma_commit_both(empty0 + j8);
                        if (fine)
                            ti = clock32();
                        o += 3072;
                        if (o == wrap)
                            o = 0;
                        j8 += 8;
                        if (j8 == 8 * K24_NB) {
                            j8 = 0;
                            phase ^= 1;
                        }
                    }
                } else {
                    // tmem_full[a] of both blocks gets its arrival when all the products of this item are done
                    umma_commit_both(addr(&tmem_full[a]));
                    if (tracing)
                        tm[2 * lo + 1] = clock32();
                }
            }
            if (fine)
                tp[2 * s - 1] = ti;
        }
    } else {
        const bool nostore = DBG && (dbg & 4);
        // the trace has the times of warp 0 at 8 and of warp 7 at 36
        const bool tw = tracing && (warp == 0 || warp == 7) && lane == 0;
        uint32_t *tq = tr + (warp == 7 ? 28 : 0);
        const uint64_t evict_first = l2_evict_first();
        // this warp's part of a tile: 32 rows of the block and 128 columns
        const int r0 = (warp & 3) * 32, c0 = (warp >> 2) * 128;
        // its buffer of 4 KB for the boxes of every item but the last
        const uint32_t buf = smem + U * K24_UNIT + warp * C_BYTES;
        // With opt 128 the stagger and the pause are given in cycles of the SM's clock and not in nanoseconds. Under
        // the power cap the clock is slower, and the loads and the stores slow down with it, so a pause that is right
        // in cycles stays right. The warp measures the length of a cycle from here to the end of the cluster's first item
        const bool in_cycles = (opt & 128) != 0;
        const uint32_t c_in = clock32(), t_in = timer32();
        float ns_per_cycle = 1.0f;
        // for the trace: when the tiles of the first step are there
        if (tracing && warp == 0 && rank == 0 && lane == 0) {
            mbar_wait(addr(&full[0]), 0);
            tr[7] = clock32();
        }
        for (int t = 0; t < n_items; t++) {
            const It24 w = k24_item(my[t]);
            const int row = w.row + (int)rank * BM + r0, col = w.col + c0;
            const int a = t % 2, u = t / 2;
            mbar_wait(addr(&tmem_full[a]), u & 1);
            __syncwarp();
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
            if (tw)
                tq[8 + 4 * t] = clock32();
            if (in_cycles && t == 0)
                ns_per_cycle = (float)(timer32() - t_in) / (float)(clock32() - c_in);
            const bool last = t + 1 == n_items; // the cluster's last item
            // The sums go into registers at once, and the tensor cores may start the item two after this one in set a.
            // No item waits for the set of the last item, so its boxes can be read one by one: the first store is
            // then on its way after 32 columns and not after 128
            const bool bb = last && (opt & 8) && w.mode == 0;
            uint32_t v[128];
            if (!bb)
                tmem_ld_128(tmem_d + a * BN + ((uint32_t)r0 << 16) + c0, v);
            if (t + 2 < n_items) {
                asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
                if (lane == 0)
                    mbar_arrive_block0(addr(&tmem_empty[a]));
            }
            unsigned int *flag = flags + (w.tile * 2 + rank) * K24_WOW + warp;
            // an adding piece waits until the same warp of the storing piece (the same part of C) has stored its sums
            if (w.mode == 2) {
                if (lane == 0) {
                    while (load_acquire(flag) == 0) {
                    }
                    *flag = 0; // ready for the next launch
                    asm volatile("fence.proxy.async;\n" ::: "memory");
                }
                __syncwarp();
            }
            if (tw)
                tq[9 + 4 * t] = clock32();
            // The stores of an item are spread out in time, which keeps them out of the way of the loads. The last
            // item has no loads beside it. The two pieces of a tile that is cut along k can be told to hurry as
            // well, because the adding piece has to wait until the stores of the storing piece are in memory
            // The second to last item often ends while the last item runs alone. Those steps need all that an SM can
            // load, and every store then delays them. Some of its boxes can wait until the copy thread has asked for
            // all tiles: the tensor cores still have work for some steps, and TMA is free
            const int n_defer = (opt >> 4) & 7;
            const int first_late = (n_defer && t + 2 == n_items) ? 4 - min(n_defer, 4) : 4; // the first box that waits
            const bool paced = !last && !((opt >> 0) & 1 && w.mode == 1) && !((opt >> 1) & 1 && w.mode == 2);
            if (paced && first_late > 0 && warp && stagger_ns)
                __nanosleep(in_cycles ? (uint32_t)((float)(stagger_ns * warp) * ns_per_cycle) : (uint32_t)(stagger_ns * warp));
#pragma unroll
            for (int b = 0; b < 4; b++) {
                if (b == first_late) {
                    mbar_wait(addr(&loads_done), 0);
                    __syncwarp();
                }
                if (bb)
                    tmem_ld_32(tmem_d + a * BN + ((uint32_t)r0 << 16) + c0 + 32 * b, v + 32 * b);
                // at the end the units of A and B are free, so each of the 32 boxes gets 4 KB of its own there
                const uint32_t src = last ? smem + (warp * 4 + b) * C_BYTES : buf;
                uint8_t *line = smem_raw + (src - (uint32_t)__cvta_generic_to_shared(smem_raw)) + lane * 128;
                if (!last && lane == 0)
                    tma_store_wait();
                __syncwarp();
#pragma unroll
                for (int i = 0; i < 8; i++)
                    *reinterpret_cast<float4 *>(line + ((i ^ (lane & 7)) << 4)) =
                        make_float4(__uint_as_float(v[32 * b + 4 * i]), __uint_as_float(v[32 * b + 4 * i + 1]),
                                    __uint_as_float(v[32 * b + 4 * i + 2]), __uint_as_float(v[32 * b + 4 * i + 3]));
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                __syncwarp();
                if (lane == 0) {
                    if (!nostore) {
                        if (w.mode == 2)
                            tma_reduce_add_2d(&map_C, col + 32 * b, row, src, evict_first);
                        else
                            tma_store_2d(&map_C, col + 32 * b, row, src, evict_first);
                    }
                    if (paced && b + 1 < first_late && pace_ns)
                        __nanosleep(in_cycles ? (uint32_t)((float)pace_ns * ns_per_cycle) : (uint32_t)pace_ns);
                }
            }
            if (tw)
                tq[10 + 4 * t] = clock32();
            // a storing piece: once its stores are in global memory, tell the adding piece
            if (w.mode == 1 && lane == 0) {
                tma_store_wait_done();
                asm volatile("fence.proxy.async;\n" ::: "memory");
                store_release(flag, 1);
            }
            if (tw)
                tq[11 + 4 * t] = clock32();
        }
        // the buffer must stay until TMA has read the last box
        if (lane == 0)
            tma_store_wait();
        if (tw)
            tr[warp == 7 ? 33 : 32] = clock32();
    }

    asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
    __syncthreads();
    if (tracing && threadIdx.x == 0) {
        tr[2] = clock32();
        tr[5] = timer32();
    }
    if (warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n" ::"r"(tmem_d), "r"(TMEM_COLS));
}

// What the instructions of the product loop cost one thread, on tiles of zeros. n rounds of:
//   mode 0: one product, then gap dependent multiplications      mode 1: four products and a commit
//   mode 2: a wait on a barrier that is already complete         mode 3: four products, a commit and such a wait
//   mode 4: a read of the cycle counter                          mode 5: gap dependent multiplications only
// out of each cluster: [0] cycles until the arrival that says all products are done, [1] cycles until the loop
// was through, [8 + i] cycles at which round i was through (with stamps)
__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(NT) mma_probe(uint32_t *out, int n, int gap, int stamps, int mode) {
    extern __shared__ uint8_t smem_raw[];
    __shared__ __align__(8) uint64_t done, ready, sink;
    __shared__ uint32_t tmem_base;
    __shared__ uint32_t ts[512];
    uint32_t smem = ((uint32_t)__cvta_generic_to_shared(smem_raw) + 1023) & ~1023u;
    uint8_t *tiles = smem_raw + (smem - (uint32_t)__cvta_generic_to_shared(smem_raw));
    for (int i = threadIdx.x; i < 2 * K24_UNIT / 4; i += NT)
        reinterpret_cast<uint32_t *>(tiles)[i] = 0;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    uint32_t rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(rank));
    const uint32_t bar = (uint32_t)__cvta_generic_to_shared(&done), bar_ready = (uint32_t)__cvta_generic_to_shared(&ready),
                   bar_sink = (uint32_t)__cvta_generic_to_shared(&sink);
    if (threadIdx.x == 0) {
        mbar_init(bar, 1);
        mbar_init(bar_ready, 1);
        mbar_init(bar_sink, 1);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar_ready) : "memory"); // phase 0 of ready is complete
    }
    cluster_sync();
    if (warp == MMA_WARP) {
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;\n" ::"r"(
                         (uint32_t)__cvta_generic_to_shared(&tmem_base)),
                     "r"(TMEM_COLS));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;\n");
    }
    // both blocks have their tensor memory before the first product
    cluster_sync();
    if (warp == MMA_WARP && rank == 0 && lane == 0) {
        const uint64_t da = smem_desc(smem, 16, 1024), db = smem_desc(smem + K24_UNIT, BK * 128, 1024);
        const uint32_t idesc = IDESC | ((uint32_t)(BN >> 3) << 17);
        uint32_t x = 12345 + blockIdx.x;
        const uint32_t t0 = clock32();
        for (int i = 0; i < n; i++) {
            if (mode == 0)
                umma(0, da + 2 * (i & 3), db + 128 * (i & 3), idesc, i > 0 ? 1u : 0u);
            if (mode == 1 || mode == 3) {
                umma(0, da, db, idesc, i > 0 ? 1u : 0u);
                umma(0, da + 2, db + 128, idesc, 1u);
                umma(0, da + 4, db + 256, idesc, 1u);
                umma(0, da + 6, db + 384, idesc, 1u);
                umma_commit_both(bar_sink);
            }
            if (mode == 2 || mode == 3)
                mbar_wait(bar_ready, 0);
            if (mode == 4)
                x += clock32();
            for (int g = 0; g < gap; g++)
                x = x * 1664525u + 1013904223u;
            if (stamps)
                ts[i & 511] = clock32() - t0;
        }
        const uint32_t t1 = clock32();
        umma_commit_both(bar);
        mbar_wait(bar, 0);
        const uint32_t t2 = clock32();
        uint32_t *o = out + (blockIdx.x / 2) * 600;
        o[0] = t2 - t0;
        o[1] = t1 - t0;
        o[2] = x;
        if (stamps)
            for (int i = 0; i < n && i < 512; i++)
                o[8 + i] = ts[i];
    }
    // block 1 stays until block 0 is through: the products and the arrivals of block 0 reach into block 1
    if (warp == MMA_WARP && rank == 1 && lane == 0)
        mbar_wait(bar, 0);
    asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
    __syncthreads();
    if (warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n" ::"r"(0), "r"(TMEM_COLS));
}

// Holds every SM for ns nanoseconds without work, to see what a waiting SM draws. Lane 0 of warp 5 sleeps and then
// arrives on a barrier. The threads of warps 0 to warps - 1 wait for that barrier: mode 0 spins as mbar_wait does,
// mode 1 waits with a time hint (sleeps until a barrier event), mode 2 looks at it between sleeps of 2 us.
// All other threads wait at the block barrier. tmem: the cluster also holds its tensor memory
__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(NT) hold(int mode, uint32_t ns, int warps, int tmem) {
    __shared__ __align__(8) uint64_t gate;
    __shared__ uint32_t tmem_base;
    const uint32_t bar = (uint32_t)__cvta_generic_to_shared(&gate);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const uint32_t t0 = timer32();
    if (threadIdx.x == 0) {
        mbar_init(bar, 1);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    cluster_sync();
    if (tmem && warp == MMA_WARP) {
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;\n" ::"r"(
                         (uint32_t)__cvta_generic_to_shared(&tmem_base)),
                     "r"(TMEM_COLS));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;\n");
    }
    if (warp == MMA_WARP) {
        if (lane == 0) {
            while (timer32() - t0 < ns)
                __nanosleep(2000);
            asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory");
        }
    } else if (warp < warps) {
        if (mode == 0)
            mbar_wait(bar, 0);
        else if (mode == 1)
            mbar_wait_sleep(bar, 0, 50000);
        else {
            uint32_t done = 0;
            while (!done) {
                __nanosleep(2000);
                asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                             : "=r"(done)
                             : "r"(bar), "r"(0)
                             : "memory");
            }
        }
    }
    asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
    __syncthreads();
    if (tmem && warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n" ::"r"(0), "r"(TMEM_COLS));
}
