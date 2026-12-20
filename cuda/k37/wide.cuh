#pragma once
#include "../k27/k27.cuh"

namespace k37 {
using namespace k26;
using BF=__nv_bfloat16;

// Keep the 128 KiB A tile for both reductions. The 128 and 96 column
// results use different regions of TMEM so the first can drain early.
__global__ void wide(const __grid_constant__ CUtensorMap a,const __grid_constant__ CUtensorMap b,
                     const __grid_constant__ CUtensorMap c,const __grid_constant__ CUtensorMap tail) {
    constexpr int steps=8, slots=5, ready=2*slots, done=ready+2;
    constexpr int split=steps*16384, end=split+slots*16384;
    static_assert(end+4*4096==224*1024);
    extern __shared__ __align__(1024) unsigned char data[];
    __shared__ uint64_t bars[done+1];
    __shared__ uint32_t base;
    uint32_t mem=__cvta_generic_to_shared(data), mb=__cvta_generic_to_shared(bars);
    int warp=threadIdx.x/32,lane=threadIdx.x%32;
    int col=blockIdx.x*224;
    if (!threadIdx.x)
        asm volatile("prefetch.tensormap [%0]; prefetch.tensormap [%1]; prefetch.tensormap [%2];"
                     :: "l"(&a),"l"(&b),"l"(&c));
    if (warp==4 && lane<=done) {
        mbar_init(mb+8*lane,lane==done ? 4 : 1);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    if (warp==4) {
        if (!lane) {
#pragma unroll
            for (int i=0;i<steps*2;++i) {
                int s=i%steps,slot=i%slots;
                if (i>=slots) mbar_wait(mb+8*(slots+slot),(i/slots-1)&1);
                uint32_t bar=mb+slot*8;
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                             :: "r"(bar),"r"(i<steps ? 32768 : 12288) : "memory");
                tma_load1(mem+split+slot*16384,i<steps ? &b : &tail,s*64,col+i/steps*128,bar);
                if (i<steps) tma_load1(mem+s*16384,&a,s*64,0,bar);
            }
        }
    } else if (warp==5) {
        uint32_t ptr=__cvta_generic_to_shared(&base);
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(ptr));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
        const uint64_t da=smem_desc(mem,16,1024),db=smem_desc(mem+split,16,1024);
#pragma unroll
        for (int i=0;i<2*steps;++i) {
            int slot=i%slots;
            mbar_wait(mb+8*slot,(i/slots)&1);
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            if (elect_one()) {
                int width=i<steps ? 128 : 96;
                uint32_t desc=(1u<<4)|(1u<<7)|(1u<<10)|((width/8)<<17)|(8u<<24);
#pragma unroll
                for (int j=0;j<4;++j)
                    umma1(i/steps*256,da+i%steps*1024+2*j,db+slot*1024+2*j,desc,(i%steps)|j);
                if (i+slots<2*steps) umma_commit1(mb+8*(slots+slot));
                if (i%steps==steps-1) umma_commit1(mb+8*(ready+i/steps));
            }
        }
        if (!lane) mbar_wait(mb+8*done,0);
        __syncwarp();
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 0, 512;");
    } else {
        int y=warp*32;
#pragma unroll
        for (int t=0;t<2;++t) {
            mbar_wait(mb+8*(ready+t),0);
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll
            for (int x=0;x<(t ? 96 : 128);x+=32) {
                uint32_t v[32];
                k27::read32((y<<16)+256*t+x,v);
                // The second strip can use A's storage once all MMAs finish.
                int pos=t ? x*512+warp*4096 : end+warp*4096;
                if (!t && x && !lane) store_wait();
                __syncwarp();
                auto *dst=reinterpret_cast<uint4 *>(data+pos+lane*128);
#pragma unroll
                for (int j=0;j<8;++j)
                    dst[j^(lane&7)]=make_uint4(v[4*j],v[4*j+1],v[4*j+2],v[4*j+3]);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncwarp();
                if (!lane) tma_store(&c,col+t*128+x,y,mem+pos,l2_evict_first());
            }
        }
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncwarp();
        if (!lane) {
            mbar_arrive(mb+8*done);
            store_wait();
        }
    }
}

inline bool setup_wide(k27::Kernel &p,const BF*a,const BF*b,float*c) {
    constexpr int k=512, n=32768;
    p.a=map_2d(a,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,128,k,128,64);
    p.b=map_2d(b,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,n,k,128,64);
    p.c=map_2d(c,CU_TENSOR_MAP_DATA_TYPE_FLOAT32,128,n,32,32);
    p.tail=map_2d(b,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,n,k,96,64);
    constexpr int bytes=224*1024;
    if (cudaFuncSetAttribute(wide,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes)!=cudaSuccess) return false;
    p.run=[](const k27::Kernel &t,cudaStream_t s) {
        wide<<<(n+223)/224,192,bytes,s>>>(t.a,t.b,t.c,t.tail);
    };
    return true;
}
}
