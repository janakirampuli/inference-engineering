#pragma once
#include "../k27/k27.cuh"

namespace k33 {
using namespace k26;

// 70 pairs each compute two 256 x 192 tiles. The first result can
// leave tensor memory while the second accumulates in different columns.
template<int Stages=7, int Writers=4, int Band=1>
__global__ void __cluster_dims__(2,1,1)
overlap(const __grid_constant__ CUtensorMap a, const __grid_constant__ CUtensorMap b,
        const __grid_constant__ CUtensorMap c) {
    constexpr int bytes=28*1024, ready=2*Stages, done=ready+2, steps=40;
    static_assert(Stages*bytes+Writers*4096<=224*1024 && done<32 && Writers==4);
    extern __shared__ __align__(1024) unsigned char data[];
    __shared__ uint64_t bars[done+1];
    __shared__ uint32_t base;
    uint32_t mem=__cvta_generic_to_shared(data), mb=__cvta_generic_to_shared(bars);
    int warp=threadIdx.x/32, lane=threadIdx.x%32, rank=blockIdx.x%2;
    constexpr bool leader=Band==5;
    static_assert(Band==1 || Band==5);
    int row=(blockIdx.y*Band+blockIdx.x/2%Band)*512+rank*128;
    int col=blockIdx.x/(2*Band)*192;
    if (!threadIdx.x)
        asm volatile("prefetch.tensormap [%0]; prefetch.tensormap [%1]; prefetch.tensormap [%2];"
                     :: "l"(&a),"l"(&b),"l"(&c));
    if (warp==Writers && lane<=done) {
        mbar_init(mb+8*lane,lane<Stages ? (leader ? 1 : 2)+int(lane==0) : lane==done ? Writers : 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    cluster_arrive();
    cluster_wait();
    int slot=0, phase=0;
    if (warp==Writers) {
        uint32_t full=in_block0(mb);
        if (leader && !elect_one()) return;
#pragma unroll 1
        for (int t=0; t<2; ++t) {
            int y=row+t*256;
            int x=col+rank*96;
#pragma unroll 1
            for (int s=0; s<steps; ++s) {
                if (!leader || t || s>=Stages) mbar_wait(mb+8*(Stages+slot),phase^1);
                if (leader || elect_one()) {
                    uint32_t bar=full+8*slot, dst=mem+slot*bytes;
                    if (!leader || !rank)
                        asm volatile("mbarrier.arrive.expect_tx.shared::cluster.b64 _, [%0], %1;"
                                     :: "r"(bar),"r"(leader ? 2*bytes : bytes) : "memory");
                    k27::load<2>(dst,&a,s*64,y,bar);
                    asm volatile("cp.async.bulk.tensor.3d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes "
                                 "[%0], [%1, {0, %2, %3}], [%4];"
                                 :: "r"(dst+16384),"l"(&b),"r"(s*64),"r"(x/32),"r"(bar) : "memory");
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
            const uint64_t db=(smem_desc(mem+16384,4096,512)&~(7ull<<61))|(4ull<<61);
            constexpr uint32_t desc=(1u<<4)|(1u<<7)|(1u<<10)|(1u<<16)|(24u<<17)|(16u<<24);
#pragma unroll 1
            for (int t=0; t<2; ++t) {
#pragma unroll 1
                for (int s=0; s<steps; ++s) {
                    mbar_wait(mb+8*slot,phase);
                    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                    if (elect_one()) {
                        uint32_t off=slot*(bytes/16);
#pragma unroll
                        for (int j=0; j<4; ++j) umma(t*256,da+off+2*j,db+off+64*j,desc,s|j);
                        if (!leader || !t || s+Stages<steps) umma_commit_both(mb+8*(Stages+slot));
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
            for (int j=0; j<24/Writers; ++j) {
                int box=j*Writers+warp, x=box/4*32;
                uint32_t v[32];
                k27::read32((y<<16)+256*t+x,v);
                // Only the last tile can borrow the input ring for output.
                uint32_t pos=t ? box*4096 : Stages*bytes+warp*4096;
                if (!t && j && !lane) store_wait();
                __syncwarp();
                auto *dst=reinterpret_cast<uint4 *>(data+pos+lane*128);
#pragma unroll
                for (int i=0; i<8; ++i)
                    dst[i^(lane&7)]=make_uint4(v[4*i],v[4*i+1],v[4*i+2],v[4*i+3]);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncwarp();
                if (!lane) tma_store(&c,col+x,row+y+t*256,mem+pos,l2_evict_first());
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

template<int Band=1>
inline bool setup_overlap(k27::Kernel &p,const __nv_bfloat16 *a,const __nv_bfloat16 *b,float *c) {
    constexpr int m=2560,k=2560,n=2560;
    p.a=map_2d(a,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,m,k,128,64);
    // Each peer loads 96 columns as three 64-byte strips.
    cuuint64_t shape[]={32, (cuuint64_t)k, (cuuint64_t)n/32}, strides[]={(cuuint64_t)n*2,64};
    cuuint32_t box[]={32,64,3}, elem[]={1,1,1};
    if (cuTensorMapEncodeTiled(&p.b,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,3,const_cast<__nv_bfloat16 *>(b),
        shape,strides,box,elem,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_64B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)!=CUDA_SUCCESS) return false;
    p.c=map_2d(c,CU_TENSOR_MAP_DATA_TYPE_FLOAT32,m,n,32,32);
    constexpr int smem=(7*28+4*4)*1024;
    if (cudaFuncSetAttribute(overlap<7,4,Band>,cudaFuncAttributeMaxDynamicSharedMemorySize,
                             smem)!=cudaSuccess) return false;
    p.run=[](const k27::Kernel &t,cudaStream_t s) {
        overlap<7,4,Band><<<dim3(28*Band,5/Band),192,smem,s>>>(t.a,t.b,t.c);
    };
    return true;
}
} // namespace k33
