#pragma once
#include "../k32/share.cuh"

namespace k34 {
using namespace k26;

// The complete reduction fits on chip. A 128x32 output tile occupies
// 16 columns of tensor memory on each side of the pair.
template<int Steps,int Group>
__global__ void __cluster_dims__(4,1,1)
slim(const __grid_constant__ CUtensorMap a, const __grid_constant__ CUtensorMap b,
     const __grid_constant__ CUtensorMap c) {
    constexpr int ready=Steps/Group,done=ready+1,bytes=10240*Group;
    static_assert((Steps==8 && Group==2) || (Steps==16 && Group==1));
    extern __shared__ __align__(1024) unsigned char data[];
    __shared__ uint64_t bars[done+1];
    __shared__ uint32_t base;
    uint32_t mem=__cvta_generic_to_shared(data), mb=__cvta_generic_to_shared(bars);
    int warp=threadIdx.x/32, lane=threadIdx.x%32, rank=blockIdx.x%2;
    int row=blockIdx.y*128+rank*64, col=blockIdx.x/2*32;
    int pair=blockIdx.x%4/2;
    if (!threadIdx.x)
        asm volatile("prefetch.tensormap [%0]; prefetch.tensormap [%1]; prefetch.tensormap [%2];"
                     :: "l"(&a),"l"(&b),"l"(&c));
    if (warp==4 && lane<=done) {
        mbar_init(mb+8*lane,lane<ready ? 2+int(lane==0) : lane==done ? 4 : 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    cluster_arrive();
    cluster_wait();
    if (warp==4) {
        uint32_t full=k32::at_rank(mb,2*pair);
        if (elect_one()) {
#pragma unroll
            for (int s=0; s<ready; ++s) {
                uint32_t bar=full+8*s, dst=mem+s*bytes;
                asm volatile("mbarrier.arrive.expect_tx.shared::cluster.b64 _, [%0], %1;"
                             :: "r"(bar),"r"(bytes) : "memory");
                // The two pairs own adjacent output columns. Divide the
                // shared A copy across rows for K=1024 and across K for K=512.
                if constexpr (Group==1)
                    k32::multicast(dst+pair*4096,&a,s*64,row+pair*32,bar,5<<rank);
                else
                    k32::multicast(dst+pair*8192,&a,(2*s+pair)*64,row,bar,5<<rank);
                k27::load<2>(dst+8192*Group,&b,col+rank*16,s*Group*64,bar);
            }
        }
    } else if (warp==5) {
        uint32_t ptr=__cvta_generic_to_shared(&base);
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(ptr));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
        if (rank && !lane)
            asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(k32::at_rank(mb,2*pair)) : "memory");
        if (!rank) {
            const uint64_t da=smem_desc(mem,16,1024);
            const uint64_t db=(smem_desc(mem+8192*Group,2048,256)&~(7ull<<61))|(6ull<<61);
            constexpr uint32_t desc=(1u<<4)|(1u<<7)|(1u<<10)|(1u<<16)|(4u<<17)|(8u<<24);
#pragma unroll
            for (int s=0; s<ready; ++s) {
                mbar_wait(mb+8*s,0);
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                if (elect_one()) {
                    uint32_t off=s*(bytes/16);
#pragma unroll
                    for (int j=0; j<4*Group; ++j)
                        umma(0,da+off+(j/4)*512+2*(j%4),db+off+32*j,desc,s|j);
                }
            }
            if (elect_one()) k32::commit_to(mb+8*ready,3<<(2*pair));
        }
        __syncwarp();
        mbar_wait(mb+8*done,0);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 0, 512;");
    } else {
        mbar_wait(mb+8*ready,0);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        int y=warp*32, r=row+y%64, x=col+(y/64)*16;
        uint32_t v[16];
        k28::read16(y<<16,v);
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncwarp();
        if (!lane) mbar_arrive(mb+8*done);
        auto *dst=reinterpret_cast<uint4 *>(data+warp*2048+lane*64);
#pragma unroll
        for (int i=0; i<4; ++i)
            dst[i^((lane/2)&3)]=make_uint4(v[4*i],v[4*i+1],v[4*i+2],v[4*i+3]);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (!lane) {
            tma_store(&c,x,r,mem+warp*2048,l2_evict_first());
            store_wait();
        }
    }
}

template<int Steps,int Group>
inline bool setup_slim(k27::Kernel &p,const __nv_bfloat16 *a,const __nv_bfloat16 *b,float *c,int m,int k,int n) {
    if (m!=512 || n!=512 || k!=Steps*64) return false;
    p.a=map_2d(a,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,m,k,Group==1 ? 32 : 64,64);
    p.b=map_2d(b,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,k,n,64*Group,16);
    p.c=map_2d(c,CU_TENSOR_MAP_DATA_TYPE_FLOAT32,m,n,32,16);
    constexpr int bytes=Steps*10240;
    if (cudaFuncSetAttribute(slim<Steps,Group>,cudaFuncAttributeMaxDynamicSharedMemorySize,
                             bytes)!=cudaSuccess) return false;
    p.run=[](const k27::Kernel &t,cudaStream_t s) {
        slim<Steps,Group><<<dim3(32,4),192,bytes,s>>>(t.a,t.b,t.c);
    };
    return true;
}
} // namespace k34
