#pragma once
#include "../k27/k27.cuh"

namespace k28 {
using namespace k26;

__device__ __forceinline__ void copy3(uint32_t dst, const CUtensorMap *map, int y, int z, uint32_t bar) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {0, %2, %3}], [%4];" :: "r"(dst), "l"(map), "r"(y), "r"(z), "r"(bar) : "memory");
}

// A single input stage contains T adjacent 64-wide slices along K.
template<int W, int T, bool NT, int Writers, int KiB>
__global__ __launch_bounds__((Writers+3)*32)
void batch_gemm(const __grid_constant__ CUtensorMap a, const __grid_constant__ CUtensorMap b,
                const __grid_constant__ CUtensorMap c, int steps) {
    constexpr int bytes_a = UNIT*T, bytes_b = W*128*T, bytes = bytes_a + bytes_b;
    constexpr int stages = KiB*1024 / bytes, ready = 2*stages, done = ready + 1;
    static_assert(W % 32 == 0 && W <= 256 && stages >= 2 && T <= 4);
    extern __shared__ __align__(1024) unsigned char data[];
    __shared__ uint64_t bars[done+1];
    __shared__ uint32_t base;
    uint32_t mem = __cvta_generic_to_shared(data), mb = __cvta_generic_to_shared(bars);
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int row = blockIdx.y * 128, col = blockIdx.x * W;
    if (warp == Writers && lane <= done) {
        mbar_init(mb + 8*lane, lane < stages ? 2 : lane == done ? Writers : 1);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    int slot = 0, phase = 0;
    if (warp == Writers || warp == Writers+1) {
        bool copy_a = warp == Writers;
        if (!lane) {
            for (int s = 0; s < steps; ++s) {
                if (s >= stages) mbar_wait(mb + (stages+slot)*8, phase ^ 1);
                uint32_t bar = mb + slot*8, dst = mem + slot*bytes;
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                             :: "r"(bar), "r"(copy_a ? bytes_a : bytes_b) : "memory");
                if (copy_a) copy3(dst, &a, row, T*s, bar);
                else if constexpr (NT) copy3(dst + bytes_a, &b, col, T*s, bar);
                else if constexpr (W == 64) tma_load1(dst + bytes_a, &b, col, T*s*64, bar);
                else copy3(dst + bytes_a, &b, T*s*64, col/64, bar);
                if (++slot == stages) slot = 0, phase ^= 1;
            }
        }
    } else if (warp == Writers+2) {
        uint32_t ptr = __cvta_generic_to_shared(&base);
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(ptr));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
        const uint64_t da = smem_desc(mem,16,1024), db = smem_desc(mem + bytes_a, NT ? 16 : T*8192,1024);
        constexpr uint32_t desc = (1u<<4) | (1u<<7) | (1u<<10) | (!NT<<16) | ((W/8)<<17) | (8u<<24);
        for (int s = 0; s < steps; ++s) {
            mbar_wait(mb + slot*8, phase);
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            if (elect_one()) {
                uint32_t at = slot * (bytes/16);
#pragma unroll
                for (int i = 0; i < T * 4; ++i) {
                    uint32_t x = (i/4)*1024 + 2*(i%4);
                    uint32_t y = NT ? (i/4)*(W*8) + 2*(i%4) : i*128;
                    umma1(0, da + at + x, db + at + y, desc, s | i);
                }
                umma_commit1(mb + (stages+slot)*8);
            }
            if (++slot == stages) slot = 0, phase ^= 1;
        }
        if (elect_one()) umma_commit1(mb + ready*8);
        __syncwarp();
        mbar_wait(mb + done*8, 0);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 0, 512;");
    } else {
        int r = (warp & 3)*32;
        mbar_wait(mb + ready*8, 0);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll
        for (int j = 0; j < (W+8*Writers-1)/(8*Writers); ++j) {
            int x = j*8*Writers + (warp/4)*32;
            if (x >= W) continue;
            uint32_t v[32];
            k27::read32((r << 16) + x, v);
            uint32_t off = (j*Writers + warp)*BOX_BYTES;
            auto *dst = reinterpret_cast<uint4 *>(data + off + lane*128);
#pragma unroll
            for (int i = 0; i < 8; ++i)
                dst[i ^ (lane & 7)] = make_uint4(v[4*i],v[4*i+1],v[4*i+2],v[4*i+3]);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (!lane) tma_store(&c,col+x,row+r,mem+off,l2_evict_first());
        }
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncwarp();
        if (!lane) {
            mbar_arrive(mb + done*8);
            store_wait();
        }
    }
}

template<int W, int T, bool NT, int Writers, int KiB>
inline void batch_launch(const k27::Kernel &p, cudaStream_t stream) {
    batch_gemm<W,T,NT,Writers,KiB><<<dim3(p.g.cols,p.g.rows),(Writers+3)*32,KiB*1024,stream>>>(p.a,p.b,p.c,p.g.steps);
}

inline bool chunks(CUtensorMap &map, const void *ptr, int rows, int cols, int height, int depth) {
    cuuint64_t shape[] = {64, (cuuint64_t)rows, (cuuint64_t)(cols/64)};
    cuuint64_t stride[] = {(cuuint64_t)cols*2, 128};
    cuuint32_t box[] = {64, (cuuint32_t)height, (cuuint32_t)depth}, steps[] = {1,1,1};
    return cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void *>(ptr),
        shape,stride,box,steps,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

template<int W, int T, bool NT, int Writers = 8, int KiB = 192>
inline bool batch_setup(k27::Kernel &p, const __nv_bfloat16 *a, const __nv_bfloat16 *b, float *c,
                        int m, int k, int n, int sms) {
    if (m < 1 || k < 1 || n < 1 || k % 64 || n % (NT ? 4 : W == 64 ? 8 : 64) || sms != 148) return false;
    p.g = k27::grid(m,k,n,1,W,sms);
    if (p.g.tiles() > sms) return false;
    p.g.steps = (p.g.steps + T - 1)/T;
    if (!chunks(p.a,a,m,k,128,T)) return false;
    if constexpr (NT) {
        if (!chunks(p.b,b,n,k,W,T)) return false;
    } else if constexpr (W == 64) {
        p.b = map_2d(b,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,k,n,64*T,64);
    } else if (!chunks(p.b,b,k,n,64*T,W/64)) return false;
    p.c = map_2d(c,CU_TENSOR_MAP_DATA_TYPE_FLOAT32,m,n,32,32);
    if (cudaFuncSetAttribute(batch_gemm<W,T,NT,Writers,KiB>,cudaFuncAttributeMaxDynamicSharedMemorySize,KiB*1024) != cudaSuccess)
        return false;
    p.run = batch_launch<W,T,NT,Writers,KiB>;
    return true;
}
} // namespace k28
