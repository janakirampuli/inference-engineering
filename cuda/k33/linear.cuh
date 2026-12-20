#pragma once
#include "../k27/k27.cuh"

namespace k33 {
using namespace k26;

// With a short tail K36 can finish 128 columns first, then use the
// same shared inputs for the remaining columns while the stores run.
template<int W=224,int Tail=0>
__global__ void linear(const __grid_constant__ CUtensorMap a, const __grid_constant__ CUtensorMap b,
                       const __grid_constant__ CUtensorMap c) {
    constexpr int steps=W==192 ? 24 : 8, unroll=W==192 ? 2 : 8;
    constexpr int bytes=(128+W)*128, stages=5, ready=Tail ? 10 : 8, done=ready+1+(Tail!=0);
    static_assert(Tail>=0 && Tail<=stages && (W==224 || Tail>0));
    static_assert((W==224 || W==192) && stages*bytes<=224*1024 && stages*bytes>=W*512);
    extern __shared__ __align__(1024) unsigned char data[];
    __shared__ uint64_t bars[done+1];
    __shared__ uint32_t base;
    uint32_t mem=__cvta_generic_to_shared(data), mb=__cvta_generic_to_shared(bars);
    int warp=threadIdx.x/32, lane=threadIdx.x%32, col=blockIdx.x*W;
    if (!threadIdx.x)
        asm volatile("prefetch.tensormap [%0]; prefetch.tensormap [%1];" :: "l"(&a),"l"(&b));
    if (warp==4 && lane<=done) {
        mbar_init(mb+8*lane,lane==done ? 4 : 1);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    if (warp==4) {
        if (elect_one()) {
#pragma unroll (unroll)
            for (int s=0; s<steps; ++s) {
                int slot=s%stages;
                if (s>=stages) mbar_wait(mb+8*(stages+slot),(s/stages-1)&1);
                uint32_t bar=mb+8*slot, dst=mem+slot*bytes;
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                             :: "r"(bar),"r"(bytes) : "memory");
                tma_load1(dst+16384,&b,s*64,col,bar);
                tma_load1(dst,&a,s*64,0,bar);
            }
        }
    } else if (warp==5) {
        uint32_t ptr=__cvta_generic_to_shared(&base);
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(ptr));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
        const uint64_t da=smem_desc(mem,16,1024), db=smem_desc(mem+16384,16,1024);
        constexpr uint32_t bits=(1u<<4)|(1u<<7)|(1u<<10)|(8u<<24);
#pragma unroll (unroll)
        for (int s=0; s<steps; ++s) {
            int slot=s%stages;
            mbar_wait(mb+8*slot,(s/stages)&1);
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            if (elect_one()) {
#pragma unroll
                for (int j=0; j<4; ++j) {
                    int off=slot*(bytes/16)+2*j;
                    int width=s<steps-Tail ? W : 128;
                    umma1(0,da+off,db+off,bits|((width/8)<<17),s|j);
                }
                if (s+stages<steps) umma_commit1(mb+8*(stages+slot));
            }
        }
        if (elect_one()) umma_commit1(mb+8*ready);
        if (Tail && elect_one()) {
#pragma unroll
            for (int s=steps-Tail;s<steps;++s) {
#pragma unroll
                for (int j=0;j<4;++j) {
                    int off=s%stages*(bytes/16)+2*j;
                    umma1(128,da+off,db+off+1024,bits|(((W-128)/8)<<17),1);
                }
            }
            umma_commit1(mb+8*(ready+1));
        }
        __syncwarp();
        mbar_wait(mb+8*done,0);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 0, 512;");
    } else {
        mbar_wait(mb+8*ready,0);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        int y=warp*32;
#pragma unroll
        for (int x=0; x<W; x+=32) {
            if (Tail && x==128) {
                mbar_wait(mb+8*(ready+1),0);
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            }
            // Reuse the first 128 rows of B in each slot. The remaining
            // rows of B and all of A stay live until the second signal.
            int pos=Tail ? (x%128/32)*bytes+warp*4096+(x<128 ? 16384 : 0) : (x/32*4+warp)*4096;
            uint32_t v[32];
            k27::read32((y<<16)+x,v);
            auto *dst=reinterpret_cast<uint4 *>(data+pos+lane*128);
#pragma unroll
            for (int i=0; i<8; ++i)
                dst[i^(lane&7)]=make_uint4(v[4*i],v[4*i+1],v[4*i+2],v[4*i+3]);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (!lane) tma_store(&c,col+x,y,mem+pos,l2_evict_first());
        }
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncwarp();
        if (!lane) {
            mbar_arrive(mb+8*done);
            store_wait();
        }
    }
}

template<int W=224,int Tail=0>
inline bool setup_linear(k27::Kernel &p,const __nv_bfloat16 *a,const __nv_bfloat16 *b,float *c) {
    constexpr int k=W==192 ? 1536 : 512, n=W==192 ? 24576 : 32768;
    p.a=map_2d(a,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,128,k,128,64);
    p.b=map_2d(b,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,n,k,W,64);
    p.c=map_2d(c,CU_TENSOR_MAP_DATA_TYPE_FLOAT32,128,n,32,32);
    constexpr int shared=(W==192 ? 224 : 220)*1024;
    if (cudaFuncSetAttribute(linear<W,Tail>,cudaFuncAttributeMaxDynamicSharedMemorySize,shared)!=cudaSuccess)
        return false;
    p.run=[](const k27::Kernel &t,cudaStream_t s) {
        linear<W,Tail><<<(n+W-1)/W,192,shared,s>>>(t.a,t.b,t.c);
    };
    return true;
}
} // namespace k33
