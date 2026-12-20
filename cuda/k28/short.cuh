#pragma once
#include "../k27/k27.cuh"

namespace k28 {
using namespace k26;

__device__ __forceinline__ void read16(uint32_t addr, uint32_t *v) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
                 : "=r"(v[0]),"=r"(v[1]),"=r"(v[2]),"=r"(v[3]),"=r"(v[4]),"=r"(v[5]),"=r"(v[6]),"=r"(v[7]),
                   "=r"(v[8]),"=r"(v[9]),"=r"(v[10]),"=r"(v[11]),"=r"(v[12]),"=r"(v[13]),"=r"(v[14]),"=r"(v[15])
                 : "r"(addr));
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

// For one tile per SM and at most 8 K steps, the inputs fit in 192 KiB.
// Feed K in order, with no release barriers because the input slots are never recycled.
template<int W, int Steps, int BW, bool Direct>
__global__ __launch_bounds__(352)
void short_gemm(const __grid_constant__ CUtensorMap a, const __grid_constant__ CUtensorMap b,
                const __grid_constant__ CUtensorMap c, float *out, int n) {
    static_assert(W == 16 || W == 32 || W == 64);
    static_assert(BW == W || BW == 64);
    constexpr int bytes = UNIT + BW * 128, ready = 8, done = 9, writers = W == 64 ? 8 : 4;
    extern __shared__ __align__(1024) unsigned char data[];
    __shared__ uint64_t bars[10];
    __shared__ uint32_t base;
    uint32_t mem = __cvta_generic_to_shared(data), mb = __cvta_generic_to_shared(bars);
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int row = blockIdx.y * 128, col = blockIdx.x * W;
    if (warp == writers && lane < 10) {
        mbar_init(mb + 8*lane, lane < ready ? 2 : lane == ready ? 1 : writers);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    if (warp == writers || warp == writers + 1) {
        const bool copy_a = warp == writers;
        if (!lane) {
#pragma unroll
            for (int s = 0; s < Steps; ++s) {
                uint32_t bar = mb + 8*s;
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                             :: "r"(bar), "r"(copy_a ? UNIT : BW*128) : "memory");
                if (copy_a) tma_load1(mem + s*bytes, &a, 64*s, row, bar);
                else tma_load1(mem + s*bytes + UNIT, &b, col, 64*s, bar);
            }
        }
    } else if (warp == writers + 2) {
        uint32_t ptr = __cvta_generic_to_shared(&base);
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(ptr));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
        const uint64_t da = smem_desc(mem,16,1024);
        // Match the TMA swizzle to B's row width in bytes.
        constexpr uint64_t layout = BW == 16 ? 6 : BW == 32 ? 4 : 2;
        const uint64_t db = (smem_desc(mem + UNIT,BW*128,BW*16) & ~(7ull<<61)) | (layout<<61);
        constexpr uint32_t desc = (1u<<4) | (1u<<7) | (1u<<10) | (1u<<16) | ((W/8)<<17) | (8u<<24);
#pragma unroll
        for (int s = 0; s < Steps; ++s) {
            mbar_wait(mb + 8*s, 0);
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            if (elect_one()) {
                uint32_t delta = s * (bytes / 16);
#pragma unroll
                for (int j = 0; j < 4; ++j) umma1(0, da + delta + 2*j, db + delta + 2*BW*j, desc, s | j);
            }
        }
        if (elect_one()) umma_commit1(mb + 8*ready);
        __syncwarp();
        mbar_wait(mb + 8*done, 0);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 0, 512;");
    } else if (warp < writers) {
        int r = (warp & 3) * 32, x = (warp / 4) * 32;
        mbar_wait(mb + 8*ready, 0);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        uint32_t v[32];
        if constexpr (W == 16) read16(r << 16, v);
        else k27::read32((r << 16) + x, v);
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncwarp();
        if (!lane) mbar_arrive(mb + 8*done);
        constexpr int stride = W == 16 ? 64 : 128;
        if constexpr (Direct) {
            float *dst = out + (row + r + lane)*n + col + x;
#pragma unroll
            for (int i = 0; i < stride/4; i += 8) {
                uint64_t u[4];
#pragma unroll
                for (int z = 0; z < 4; ++z) u[z] = v[i+2*z] | (uint64_t(v[i+2*z+1]) << 32);
                asm volatile("st.global.v4.b64 [%0], {%1,%2,%3,%4};"
                             :: "l"(dst+i), "l"(u[0]), "l"(u[1]), "l"(u[2]), "l"(u[3]) : "memory");
            }
            return;
        }
        auto *dst = reinterpret_cast<uint4 *>(data + warp * BOX_BYTES + lane * stride);
#pragma unroll
        for (int j = 0; j < stride/16; ++j)
            dst[j ^ ((lane*stride/128) & (stride/16-1))] = make_uint4(v[4*j], v[4*j+1], v[4*j+2], v[4*j+3]);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (!lane) {
            tma_store(&c, col + x, row + r, mem + warp * BOX_BYTES, l2_evict_first());
            store_wait();
        }
    }
}

struct DirectKernel : k27::Kernel {
    float *out;
    int n;
};

template<int W, int Steps, int BW, bool Direct>
inline void launch(const k27::Kernel &p, cudaStream_t stream) {
    const auto *d = Direct ? static_cast<const DirectKernel *>(&p) : nullptr;
    short_gemm<W,Steps,BW,Direct><<<dim3(p.g.cols,p.g.rows),(W == 64 ? 11 : 7)*32,8*(UNIT+BW*128),stream>>>
        (p.a,p.b,p.c,d ? d->out : nullptr,d ? d->n : 0);
}

template<int W, int Steps, int BW, bool Direct>
inline bool bind(k27::Kernel &p) {
    if (cudaFuncSetAttribute(short_gemm<W,Steps,BW,Direct>, cudaFuncAttributeMaxDynamicSharedMemorySize, 8*(UNIT+BW*128)) != cudaSuccess)
        return false;
    p.run = launch<W,Steps,BW,Direct>;
    return true;
}

template<int W, int BW = 64, bool Direct = false>
inline bool setup(DirectKernel &p, const __nv_bfloat16 *a, const __nv_bfloat16 *b, float *c,
                  int m, int k, int n, int sms) {
    if (m < 1 || k < 1 || k > 512 || n < 1 || k % 8 || n % 8 || sms != 148) return false;
    if constexpr (Direct) {
        if (m % 128 || n % W || (uintptr_t(c) & 31)) return false;
        p.out = c;
        p.n = n;
    }
    p.g = k27::grid(m,k,n,1,W,sms);
    if (p.g.tiles() > sms) return false;
    p.a = map_2d(a, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, m,k,128,64);
    p.b = map_2d(b, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, k,n,64,BW);
    p.c = map_2d(c, CU_TENSOR_MAP_DATA_TYPE_FLOAT32, m,n,32,W == 16 ? 16 : 32);
    switch (p.g.steps) {
        case 1: return bind<W,1,BW,Direct>(p);
        case 2: return bind<W,2,BW,Direct>(p);
        case 3: return bind<W,3,BW,Direct>(p);
        case 4: return bind<W,4,BW,Direct>(p);
        case 5: return bind<W,5,BW,Direct>(p);
        case 6: return bind<W,6,BW,Direct>(p);
        case 7: return bind<W,7,BW,Direct>(p);
        default: return bind<W,8,BW,Direct>(p);
    }
}
} // namespace k28
