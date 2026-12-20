#pragma once
#include "../k27/k27.cuh"

namespace k30 {
using namespace k26;

// Each B copy is 64 columns wide. Independent 2D copies handle a padded last
// tile without assuming the row stride is a multiple of 64 elements.
template<int W, int Stages, int Steps, int Writers>
__global__ __launch_bounds__((Writers+2+W/64)*32)
void tile(const __grid_constant__ CUtensorMap a, const __grid_constant__ CUtensorMap b,
          const __grid_constant__ CUtensorMap c, int steps) {
    constexpr int copies = 1+W/64, ready = 2*Stages, done = ready+1;
    constexpr int bytes = (128+W)*128;
    static_assert(W == 64 || W == 128);
    static_assert(Stages*bytes >= 512*W && Stages*bytes <= 224*1024 && done < 32);
    static_assert(Writers == 8 || (Writers == 16 && W == 128));
    extern __shared__ __align__(1024) unsigned char data[];
    __shared__ uint64_t bars[done+1];
    __shared__ uint32_t base;
    uint32_t mem = __cvta_generic_to_shared(data), mb = __cvta_generic_to_shared(bars);
    int warp = threadIdx.x/32, lane = threadIdx.x%32;
    int row = blockIdx.y*128, col = blockIdx.x*W;
    if (warp == Writers && lane <= done) {
        mbar_init(mb+lane*8,lane < Stages ? copies : lane == done ? Writers : 1);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    int count = Steps ? Steps : steps;
    if (warp >= Writers && warp < Writers+copies) {
        bool left = warp == Writers;
        int group = warp-Writers-1;
        if (!lane) {
#pragma unroll (Steps ? Steps : 1)
            for (int s=0; s<count; ++s) {
                int slot = s%Stages;
                if (s >= Stages) mbar_wait(mb+8*(Stages+slot), (s/Stages-1)&1);
                uint32_t bar = mb+8*slot, dst = mem+slot*bytes;
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                             :: "r"(bar), "r"(left ? UNIT : UNIT/2) : "memory");
                if (left) tma_load1(dst,&a,s*64,row,bar);
                else tma_load1(dst+UNIT+group*(UNIT/2),&b,col+64*group,s*64,bar);
            }
        }
    } else if (warp == Writers+copies) {
        uint32_t ptr = __cvta_generic_to_shared(&base);
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(ptr));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
        const uint64_t da = smem_desc(mem,16,1024), db = smem_desc(mem+UNIT,8192,1024);
        constexpr uint32_t desc = (1u<<4)|(1u<<7)|(1u<<10)|(1u<<16)|((W/8)<<17)|(8u<<24);
#pragma unroll (Steps ? Steps : 1)
        for (int s=0; s<count; ++s) {
            int slot = s%Stages;
            mbar_wait(mb+8*slot,(s/Stages)&1);
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            if (elect_one()) {
                uint32_t off = slot*(bytes/16);
#pragma unroll
                for (int i=0; i<4; ++i) umma1(0,da+off+2*i,db+off+128*i,desc,s|i);
                if (s+Stages < count) umma_commit1(mb+8*(Stages+slot));
            }
        }
        if (elect_one()) umma_commit1(mb+8*ready);
        __syncwarp();
        mbar_wait(mb+8*done,0);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 0, 512;");
    } else {
        int r = (warp&3)*32;
        mbar_wait(mb+8*ready,0);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll
        for (int box=warp; box<W/8; box+=Writers) {
            int x = (box/4)*32;
            uint32_t v[32];
            k27::read32((r<<16)+x,v);
            auto *dst = reinterpret_cast<uint4 *>(data + box*BOX_BYTES + lane*128);
#pragma unroll
            for (int i=0; i<8; ++i)
                dst[i^(lane&7)] = make_uint4(v[4*i],v[4*i+1],v[4*i+2],v[4*i+3]);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (!lane) tma_store(&c,col+x,row+r,mem+box*BOX_BYTES,l2_evict_first());
        }
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncwarp();
        if (!lane) {
            mbar_arrive(mb+8*done);
            store_wait();
        }
    }
}

template<int W, int Stages, int Steps, int Writers>
inline void launch(const k27::Kernel &p, cudaStream_t stream) {
    tile<W,Stages,Steps,Writers><<<dim3(p.g.cols,p.g.rows),(Writers+2+W/64)*32,Stages*(128+W)*128,stream>>>
        (p.a,p.b,p.c,p.g.steps);
}

template<int W, int Stages, int Steps, int Writers = 8>
inline bool bind(k27::Kernel &p) {
    if (Steps && p.g.steps != Steps) return false;
    if (cudaFuncSetAttribute(tile<W,Stages,Steps,Writers>,cudaFuncAttributeMaxDynamicSharedMemorySize,
                             Stages*(128+W)*128) != cudaSuccess) return false;
    p.run = launch<W,Stages,Steps,Writers>;
    return true;
}
} // namespace k30
