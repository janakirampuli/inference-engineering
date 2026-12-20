#pragma once
#include "../k32/share.cuh"

namespace k38 {
using namespace k26;
using BF=__nv_bfloat16;

// B^T A^T keeps consecutive output columns in consecutive lanes.
// Both inputs have a full 128-byte row in the TMA layout.
template<int K,int N,int P>
__global__ void __cluster_dims__(2*P,1,1)
transpose(const __grid_constant__ CUtensorMap b,const __grid_constant__ CUtensorMap a,float *out) {
    constexpr int steps=K/64, ready=steps, done=steps+1, width=N/32, Writers=4;
    constexpr int Band=P, U=K==512 ? 8 : 2;
    constexpr int bytes=8192+width*128, chunk=width==16 ? 16 : 32;
    constexpr int count=128*width/(Writers*32*chunk);
    static_assert((K==512 || K==1024) && ((N==512 && P==1) || (N==2048 && P==2)));
    static_assert(bytes*steps<=224*1024 && 16%P==0 && count>0);
    extern __shared__ __align__(1024) unsigned char data[];
    __shared__ uint64_t bars[done+1];
    __shared__ uint32_t base;
    uint32_t mem=__cvta_generic_to_shared(data),mb=__cvta_generic_to_shared(bars);
    int warp=threadIdx.x/32,lane=threadIdx.x%32,rank=blockIdx.x%2;
    int pair=blockIdx.x/2%P;
    int col=(blockIdx.y*Band+blockIdx.x/(2*P)%Band)*128+rank*64;
    int row=(blockIdx.x/(2*P*Band)*P+pair)*(width*2);
    if (!threadIdx.x)
        asm volatile("prefetch.tensormap [%0]; prefetch.tensormap [%1];" :: "l"(&b),"l"(&a));
    if (warp==Writers && lane<=done) {
        mbar_init(mb+8*lane,lane==done ? Writers : 1+int(!lane));
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    cluster_arrive();
    cluster_wait();
    if (warp==Writers) {
        uint32_t full=k32::at_rank(mb,2*pair);
        if (elect_one()) {
#pragma unroll (U)
            for (int s=0;s<steps;++s) {
                uint32_t bar=full+8*s, dst=mem+s*bytes;
                if (!rank) asm volatile("mbarrier.arrive.expect_tx.shared::cluster.b64 _, [%0], %1;"
                                      :: "r"(bar),"r"(2*bytes) : "memory");
                k27::load<2>(dst+8192,&a,s*64,row+rank*width,bar);
                if constexpr (P==1) k27::load<2>(dst,&b,col,s*64,bar);
                else k32::multicast(dst+pair*4096,&b,col,s*64+pair*32,bar,5<<rank);
            }
        }
    } else if (warp==Writers+1) {
        uint32_t ptr=__cvta_generic_to_shared(&base);
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(ptr));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
        if (rank && !lane)
            asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(k32::at_rank(mb,2*pair)) : "memory");
        if (!rank) {
            const uint64_t left=smem_desc(mem,8192,1024), right=smem_desc(mem+8192,16,1024);
            constexpr uint32_t desc=(1u<<4)|(1u<<7)|(1u<<10)|(1u<<15)|((width/4)<<17)|(8u<<24);
#pragma unroll (U)
            for (int s=0;s<steps;++s) {
                mbar_wait(mb+8*s,0);
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                if (elect_one()) {
                    uint32_t off=s*(bytes/16);
#pragma unroll
                    for (int j=0;j<4;++j) umma(0,left+off+128*j,right+off+2*j,desc,s|j);
                }
            }
            if (elect_one()) k32::commit_to(mb+8*ready,3<<(2*pair));
        }
        __syncwarp();
        mbar_wait(mb+8*done,0);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 0, 512;");
    } else if (warp<Writers) {
        mbar_wait(mb+8*ready,0);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        int y=warp%4*32;
#pragma unroll
        for (int part=0;part<count;++part) {
            int x=(part*Writers+warp)/4*chunk;
            uint32_t v[chunk];
            if constexpr (chunk==16) k28::read16((y<<16)+x,v);
            else k27::read32((y<<16)+x,v);
            if (part==count-1) {
                asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
                __syncwarp();
                if (!lane) mbar_arrive(mb+8*done);
            }
            int start=(row+y/64*width+x)*N+col+y%64+lane;
#pragma unroll
            for (int i=0;i<chunk;++i) {
                if constexpr (K==512) asm volatile("st.global.L1::no_allocate.b32 [%0], %1;"
                    :: "l"(out+start+i*N),"r"(v[i]) : "memory");
                else out[start+i*N]=__uint_as_float(v[i]);
            }
        }
    }
}

template<int K,int N>
bool setup_transpose(k32::Shared &p,const BF*a,const BF*b,float*c) {
    constexpr int P=N==512 ? 1 : 2;
    p.out=c;
    p.a=map_2d(a,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,512,K,N/32,64);
    p.b=map_2d(b,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,K,N,64/P,64);
    constexpr int bytes=(8192+N*4)*(K/64);
    if (cudaFuncSetAttribute(transpose<K,N,P>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes)!=cudaSuccess)
        return false;
    p.run=[](const k27::Kernel &t,cudaStream_t s) {
        auto &q=static_cast<const k32::Shared &>(t);
        transpose<K,N,P><<<dim3(16384/N*P,N/(128*P)),192,bytes,s>>>(q.b,q.a,q.out);
    };
    return true;
}
} // namespace k38
