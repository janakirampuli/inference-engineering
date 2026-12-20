#pragma once

// Kernel 23 with the light trace of kernel 24 (the same places in the trace of a block), to compare the two.
// Generated from bf16gemm_23.cuh: the kernel is the same but for the clock readings. Include after k24.cuh
__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(NT)
    bf16gemm_23t(const __grid_constant__ CUtensorMap map_A, const __grid_constant__ CUtensorMap map_B,
                 const __grid_constant__ CUtensorMap map_C, unsigned int *flags, uint32_t *trace) {
    extern __shared__ uint8_t smem_raw[];
    // the same offsets in both blocks. Only block 0's full and tmem_empty are used
    __shared__ __align__(8) uint64_t full[STAGES];  // full[s]: the tiles of buffer s have arrived in both blocks
    __shared__ __align__(8) uint64_t empty[STAGES]; // empty[s]: the tensor cores are done reading buffer s
    __shared__ __align__(8) uint64_t tmem_full[2];  // tmem_full[a]: the sums in set a are done
    __shared__ __align__(8) uint64_t tmem_empty[2]; // tmem_empty[a]: warps 0 to 3 of both blocks have read set a
    __shared__ uint32_t tmem_base;

    uint32_t smem = ((uint32_t)__cvta_generic_to_shared(smem_raw) + 1023) & ~1023u;
    auto tile_A = [&](int s) { return smem + s * STAGE_BYTES; };
    auto tile_B = [&](int s) { return smem + s * STAGE_BYTES + A_BYTES; };
    auto addr = [&](uint64_t *p) { return (uint32_t)__cvta_generic_to_shared(p); };

    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    uint32_t rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(rank));
    const int cluster = blockIdx.x / 2;
    const int n_items = cluster < 68 ? 4 : 3;
    static_assert(STAGES == 6);
    uint32_t *tr = trace + blockIdx.x * K24_TRACE;
    if (threadIdx.x == 0) {
        tr[6] = tr[5]; // when the launch before this one ended in this block
        tr[4] = timer32();
        tr[0] = clock32();
    }

    if (threadIdx.x == 0) {
        for (int s = 0; s < STAGES; s++) {
            mbar_init(addr(&full[s]), 2); // one arrive.expect_tx from the TMA thread of each block
            mbar_init(addr(&empty[s]), 1);
        }
        for (int a = 0; a < 2; a++) {
            mbar_init(addr(&tmem_full[a]), 1);
            mbar_init(addr(&tmem_empty[a]), 8); // one arrival from each of warps 0 to 3 of both blocks
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    // The only cluster barrier of the kernel. After it both blocks have started and their barriers exist,
    // which the allocation below and every arrival on the other block's barriers need
    cluster_sync();
    if (threadIdx.x == 0)
        tr[1] = clock32();
    // The MMA warp of each block allocates TMEM_COLS columns of its tensor memory for two sets of 128 x BN sums.
    // The other warps do not wait for it. The copy thread needs no tensor memory, and warps 0 to 3 first
    // touch it after a product, which the MMA warp of block 0 issues after its own allocation
    if (warp == MMA_WARP) {
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], %1;\n" ::"r"(
                         (uint32_t)__cvta_generic_to_shared(&tmem_base)),
                     "r"(TMEM_COLS));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;\n");
    }
    static_assert(TMEM_COLS == 512, "the whole tensor memory is allocated, so it starts at column 0");
    uint32_t tmem_d = 0;

    // 222 whole tiles, three per cluster. Split tiles 222..255 evenly in K.
    // Even clusters store a partial first. Odd clusters do one whole tile
    // before adding their partial. Group the first whole tiles by start time
    // so clusters loading the same K range also share nearby rows of A.
    auto work = [&](int t, Work &w) {
        if (t >= n_items)
            return false;
        int odd = cluster & 1;
        bool split = cluster < 68 && t == odd;
        int j = t - (cluster < 68 && t > odd);
        int tile = j * 74 + cluster;
        if (j == 0 && cluster < 68)
            tile = odd * 34 + cluster / 2;
        if (split)
            tile = 222 + cluster / 2;
        w = {tile / 16 * 256,         tile % 16 * 256,  split && odd ? 32 : 0,
             split && !odd ? 32 : 64, split ? odd : -1, split ? cluster / 2 : 0};
        return true;
    };
    if (warp == TMA_WARP) {
        if (lane == 0) {
            int it = 0, stage = 0, parity = 1;
            Work w;
            for (int i = 0; work(i, w); i++) {
                int block_row = w.row + rank * BM, b_col = w.col + rank * BN_HALF;
                for (int kt = w.k0; kt < w.k1; kt++, it++) {
                    int s = stage;
                    // wait until the tensor cores are done with the tile that used buffer s before
                    if (it >= STAGES)
                        mbar_wait(addr(&empty[s]), parity);
                    if (++stage == STAGES) {
                        stage = 0;
                        parity ^= 1;
                    }
                    mbar_arrive_expect_tx_block0(addr(&full[s]), STAGE_BYTES);
                    tma_load_2d(tile_A(s), &map_A, kt * BK, block_row, addr(&full[s]));
                    asm volatile("cp.async.bulk.tensor.3d.cta_group::2.shared::cluster.global.mbarrier::complete_"
                                 "tx::bytes [%0], [%1, {%5, %2, %3}], [%4];\n" ::"r"(tile_B(s)),
                                 "l"(&map_B), "r"(kt * BK), "r"(b_col / 64), "r"(in_block0(addr(&full[s]))), "r"(0)
                                 : "memory");
                }
            }
        }
    } else if (warp == MMA_WARP) {
        if (rank == 0 && lane == 0) {
            // this loop issues the products for both SMs and must keep up with the tensor cores (4 products of
            // 256 x 256 x 16 take about 512 cycles), so it keeps a running buffer index and parity instead of
            // dividing by STAGES, and it adds offsets to two descriptors made once
            int t = 0, s = 0;
            uint32_t phase = 0;
            uint32_t full0 = addr(&full[0]), empty0 = addr(&empty[0]);
            uint64_t da0 = smem_desc(tile_A(0), 16, 1024), db0 = smem_desc(tile_B(0), BK * 128, 1024);
            Work w;
            uint32_t idesc = IDESC | ((uint32_t)(BN >> 3) << 17);
            uint32_t *tm = tr + K24_TRACE_ITEM;
            tr[3] = clock32();
            for (; work(t, w); t++) {
                // set a is used by tiles a, a + 2, a + 4, ... of this cluster, so tile t is its (t / 2)-th use.
                // wait until warps 0 to 3 of both blocks have read the tile two before out of set a
                int a = t % 2, u = t / 2;
                uint32_t tmem_a = tmem_d + a * BN;
                if (u >= 1) {
                    const uint32_t t0 = clock32();
                    mbar_wait(addr(&tmem_empty[a]), (u - 1) & 1);
                    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                    tm[2 * t] = clock32() - t0;
                }
                for (int kt = w.k0; kt < w.k1; kt++) {
                    mbar_wait(full0 + 8 * s, phase);
                    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                    // 4 tcgen05.mma of 256 x BN x 16 each: the descriptors hold addresses / 16, so step kk of
                    // buffer s is (s * STAGE_BYTES + 32 kk) / 16 further for A and (s * STAGE_BYTES + 2048 kk) /
                    // 16 further for B
                    uint64_t off = (uint64_t)((s * STAGE_BYTES) >> 4);
#pragma unroll
                    for (int kk = 0; kk < BK / 16; kk++)
                        umma(tmem_a, da0 + off + 2 * kk, db0 + off + 128 * kk, idesc,
                             (kt > w.k0 || kk > 0) ? 1u : 0u);
                    umma_commit_both(empty0 + 8 * s);
                    if (++s == STAGES) {
                        s = 0;
                        phase ^= 1;
                    }
                }
                // tmem_full[a] of both blocks gets its arrival when all the products of this tile are done
                umma_commit_both(addr(&tmem_full[a]));
                tm[2 * t + 1] = clock32();
            }
        }
    } else {
        // One reusable box per warp. Keep the same allocation as K22.
        uint64_t evict_first = l2_evict_first();
        int t = 0;
        Work w;
        // the trace has the times of warp 0 at 8 and of warp 3 at 36
        const bool tw = (warp == 0 || warp == 3) && lane == 0;
        uint32_t *tq = tr + (warp == 3 ? 28 : 0);
        if (warp == 0 && rank == 0 && lane == 0) {
            mbar_wait(addr(&full[0]), 0);
            tr[7] = clock32();
        }
        for (; work(t, w); t++) {
            int block_row = w.row + rank * BM, block_col = w.col;
            int a = t % 2, u = t / 2;
            mbar_wait(addr(&tmem_full[a]), u & 1);
            __syncwarp();
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
            if (tw)
                tq[8 + 4 * t] = clock32();
            unsigned int *flag = flags + (w.split * 2 + rank) * 4 + warp;
            // piece 1 adds to C only after the same warp of piece 0 (the same 32 rows) has stored its sums there
            if (w.piece == 1) {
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
            bool last = t + 1 == n_items;  // the cluster's last item
            bool reused = t + 2 < n_items; // a later item uses set a again
            // Stagger the four warps so they do not all contend with the input copies at once.
            if (!last && warp)
                __nanosleep(350 * warp);
            for (int c0 = 0; c0 < BN; c0 += 32) {
                float v[32];
                tmem_load_32(tmem_d + a * BN + ((uint32_t)(warp * 32) << 16) + c0, v);
                // after the last load the tensor cores may start the tile two after this one in set a.
                // Without such a tile nothing is sent, so a block needs nothing of the other block at its end
                if (c0 + 32 == BN && reused) {
                    asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
                    if (lane == 0)
                        mbar_arrive_block0(addr(&tmem_empty[a]));
                }
                // At the end the input stages are free, so all eight stores
                // can run without waiting for a reusable buffer.
                uint32_t off = last ? (warp * 8 + c0 / 32) * C_BYTES : STAGES * STAGE_BYTES + 2 * warp * C_BYTES;
                uint32_t src = smem + off;
                uint8_t *row = smem_raw + (src - (uint32_t)__cvta_generic_to_shared(smem_raw)) + lane * 128;
                if (!last && lane == 0)
                    tma_store_wait();
                __syncwarp();
                // 8 chunks of 16 bytes, in the order of the 128-byte swizzle: chunk i of row r is at i ^ (r % 8).
                // TMA undoes the swizzle on the way to C
                for (int i = 0; i < 8; i++)
                    *reinterpret_cast<float4 *>(row + ((i ^ (lane & 7)) << 4)) =
                        make_float4(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]);
                // make the warp's writes visible to TMA, then lane 0 sends the 32 x 32 box to C.
                // TMA drops the part of a box that lies outside C
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                __syncwarp();
                if (lane == 0) {
                    if (w.piece == 1)
                        tma_reduce_add_2d(&map_C, block_col + c0, block_row + warp * 32, src, evict_first);
                    else
                        tma_store_2d(&map_C, block_col + c0, block_row + warp * 32, src, evict_first);
                    // Space out writes competing with the TMA loads. No delay
                    // before the release flag or on the critical final tile.
                    if (!last && c0 + 32 < BN)
                        __nanosleep(700);
                }
            }
            if (tw)
                tq[10 + 4 * t] = clock32();
            // piece 0: once its stores are in global memory, tell piece 1
            if (w.piece == 0 && lane == 0) {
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
            tr[warp == 3 ? 33 : 32] = clock32();
    }

    // a block frees its tensor memory when its own warps are done with it. It does not wait for the other block
    asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0) {
        tr[2] = clock32();
        tr[5] = timer32();
    }
    if (warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, %1;\n" ::"r"(tmem_d), "r"(TMEM_COLS));
}
