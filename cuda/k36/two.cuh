#pragma once
#include "../k28/short.cuh"

namespace k36 {
using namespace k26;

// Nine tiles cover N=2112. All pairs compute two tiles, 240 columns each.
template<int Band,bool Dual,int Steps=112>
__global__ void __cluster_dims__(2,1,1)
two(const __grid_constant__ CUtensorMap a, const __grid_constant__ CUtensorMap b,
    const __grid_constant__ CUtensorMap c,const __grid_constant__ CUtensorMap tail,int pause) {
    constexpr int Stages=6, Writers=4, bytes=31*1024, ready=2*Stages, done=ready+2, steps=Steps;
    static_assert(Stages*bytes+Writers*4096<=224*1024 && done<32 && Writers==4);
    extern __shared__ __align__(1024) unsigned char data[];
    __shared__ uint64_t bars[done+1];
    __shared__ uint32_t base;
    uint32_t mem=__cvta_generic_to_shared(data), mb=__cvta_generic_to_shared(bars);
    int warp=threadIdx.x/32, lane=threadIdx.x%32, rank=blockIdx.x%2;
    int row=(blockIdx.y*Band+blockIdx.x/2%Band)*512+rank*128;
    int col=blockIdx.x/(2*Band)*240;
    if (!threadIdx.x)
        asm volatile("prefetch.tensormap [%0]; prefetch.tensormap [%1]; prefetch.tensormap [%2];"
                     :: "l"(&a),"l"(&b),"l"(&c));
    if (warp==Writers && lane<=done) {
        mbar_init(mb+8*lane,lane<Stages ? 1+int(lane==0) : lane==done ? Writers : 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    cluster_arrive();
    cluster_wait();
    int slot=0, phase=0;
    if (warp==Writers || warp==Writers+2) {
        uint32_t full=in_block0(mb);
#pragma unroll 1
        for (int t=0; t<2; ++t) {
            int y=row+t*256;
            int x=col+rank*120;
#pragma unroll 1
            for (int s=0; s<steps; ++s) {
                mbar_wait(mb+8*(Stages+slot),phase^1);
                if (elect_one()) {
                    uint32_t bar=full+8*slot, dst=mem+slot*bytes;
                    if (!rank && warp==Writers)
                        asm volatile("mbarrier.arrive.expect_tx.shared::cluster.b64 _, [%0], %1;"
                                     :: "r"(bar),"r"(2*bytes) : "memory");
                    if (warp==Writers) k27::load<2>(dst,&a,s*64,y,bar);
                    if (!Dual || warp==Writers+2) k27::load<2>(dst+16384,&b,s*64,x,bar);
                }
                if (++slot==Stages) slot=0,phase^=1;
            }
        }
    } else if (warp==Writers+1) {
        uint32_t ptr=__cvta_generic_to_shared(&base);
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(ptr));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
        if (rank && !lane)
            asm volatile("mbarrier.arrive_drop.shared::cluster.b64 _, [%0];" :: "r"(in_block0(mb)) : "memory");
        if (!rank) {
            const uint64_t da=smem_desc(mem,16,1024);
            const uint64_t db=smem_desc(mem+16384,16,1024);
            constexpr uint32_t desc=(1u<<4)|(1u<<7)|(1u<<10)|(30u<<17)|(16u<<24);
#pragma unroll 1
            for (int t=0; t<2; ++t) {
#pragma unroll 1
                for (int s=0; s<steps; ++s) {
                    mbar_wait(mb+8*slot,phase);
                    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                    if (elect_one()) {
                        uint32_t off=slot*(bytes/16);
#pragma unroll
                        for (int j=0; j<4; ++j) umma(t*256,da+off+2*j,db+off+2*j,desc,s|j);
                        umma_commit_both(mb+8*(Stages+slot));
                    }
                    if (++slot==Stages) slot=0,phase^=1;
                }
                if (elect_one()) umma_commit_both(mb+8*(ready+t));
            }
        }
        __syncwarp();
        mbar_wait(mb+8*done,0);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 0, 512;");
    } else {
        int y=(warp%4)*32;
#pragma unroll
        for (int t=0; t<2; ++t) {
            mbar_wait(mb+8*(ready+t),0);
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll
            for (int j=0; j<8; ++j) {
                int box=j*Writers+warp, x=box/4*32;
                uint32_t v[32];
                int stride=j==7 ? 64 : 128;
                if (j==7) k28::read16((y<<16)+256*t+x,v);
                else k27::read32((y<<16)+256*t+x,v);
                // Only the last tile can borrow the input ring for output.
                uint32_t pos=t ? box*4096 : Stages*bytes+warp*4096;
                if (!t && j && !lane) store_wait();
                __syncwarp();
                auto *dst=reinterpret_cast<uint4 *>(data+pos+lane*stride);
#pragma unroll
                for (int i=0; i<8; ++i)
                    if (i<stride/16) dst[i^((lane*stride/128)&(stride/16-1))]=make_uint4(v[4*i],v[4*i+1],v[4*i+2],v[4*i+3]);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncwarp();
                if (!lane) tma_store(j==7 ? &tail : &c,col+x,row+y+t*256,mem+pos,l2_evict_first());
                if (!t && pause && j<7) __nanosleep(pause);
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

template<int Band,bool Dual,int Pause>
inline bool setup_two(k27::Kernel &p,const __nv_bfloat16 *a,const __nv_bfloat16 *b,float *c) {
    constexpr int m=4096,k=7168,n=2112;
    p.a=map_2d(a,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,m,k,128,64);
    p.b=map_2d(b,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,n,k,120,64);
    p.c=map_2d(c,CU_TENSOR_MAP_DATA_TYPE_FLOAT32,m,n,32,32);
    p.tail=map_2d(c,CU_TENSOR_MAP_DATA_TYPE_FLOAT32,m,n,32,16);
    constexpr int smem=(6*31+4*4)*1024;
    if (cudaFuncSetAttribute(two<Band,Dual>,cudaFuncAttributeMaxDynamicSharedMemorySize,
                             smem)!=cudaSuccess) return false;
    p.run=[](const k27::Kernel &t,cudaStream_t s) {
        two<Band,Dual><<<dim3(18*Band,8/Band),(6+Dual)*32,smem,s>>>(t.a,t.b,t.c,t.tail,Pause);
    };
    return true;
}
} // namespace k36
