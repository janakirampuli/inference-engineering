#pragma once
#include "../k28/short.cuh"

namespace k31 {
using namespace k26;

// A 128 x W cluster tile uses the 2 x 2 tensor-memory layout. Each SM
// reads 64 rows of A and W/2 columns of B and writes 64 x W results.
template<int W, int Stages, int Steps, bool NT=false>
__global__ void __cluster_dims__(2,1,1)
pair_tile(const __grid_constant__ CUtensorMap a, const __grid_constant__ CUtensorMap b,
          const __grid_constant__ CUtensorMap c) {
    constexpr int bw=W/2, writers=W==32 ? 4 : W/16;
    constexpr int bytes=(64+bw)*128, ready=Steps==Stages ? Stages : 2*Stages, done=ready+1, peer=done+1;
    static_assert(Stages*bytes<=224*1024 && peer<32);
    static_assert(W==32 || W==128 || W==256);
    static_assert(!NT || W==128);
    extern __shared__ __align__(1024) unsigned char data[];
    __shared__ uint64_t bars[peer+1];
    __shared__ uint32_t base;
    uint32_t mem=__cvta_generic_to_shared(data), mb=__cvta_generic_to_shared(bars);
    int warp=threadIdx.x/32, lane=threadIdx.x%32;
    int rank=blockIdx.x%2, row=blockIdx.y*128+rank*64, col=(blockIdx.x/2)*W;
    if (warp==writers && lane<=peer) {
        mbar_init(mb+8*lane,lane<Stages ? 2 : lane==done ? writers : 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    cluster_arrive();
    cluster_wait();
    if (warp==writers) {
        uint32_t full=in_block0(mb);
        if (!lane) {
#pragma unroll
            for (int s=0; s<Steps; ++s) {
                int slot=s%Stages;
                if (s>=Stages) mbar_wait(mb+8*(Stages+slot),(s/Stages-1)&1);
                uint32_t bar=full+8*slot, dst=mem+slot*bytes;
                asm volatile("mbarrier.arrive.expect_tx.shared::cluster.b64 _, [%0], %1;"
                             :: "r"(bar), "r"(bytes) : "memory");
                k27::load<2>(dst,&a,s*64,row,bar);
                if constexpr (NT) k27::load<2>(dst+8192,&b,s*64,col+rank*bw,bar);
                else k27::load<2>(dst+8192,&b,col+rank*bw,s*64,bar);
                if constexpr (bw>64) k27::load<2>(dst+16384,&b,col+rank*bw+64,s*64,bar);
            }
        }
    } else if (warp==writers+1) {
        uint32_t ptr=__cvta_generic_to_shared(&base);
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(ptr));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
        if (rank && !lane) mbar_arrive_block0(mb+peer*8);
        if (!rank) {
            mbar_wait(mb+peer*8,0);
            const uint64_t da=smem_desc(mem,16,1024);
            constexpr int chunk=bw>64 ? 64 : bw;
            constexpr uint64_t swizzle=chunk==64 ? 2 : chunk==32 ? 4 : 6;
            const uint64_t db=(smem_desc(mem+8192,NT ? 16 : chunk*128,chunk*16)&~(7ull<<61))|(swizzle<<61);
            constexpr uint32_t desc=(1u<<4)|(1u<<7)|(1u<<10)|(!NT<<16)|((W/8)<<17)|(8u<<24);
#pragma unroll
            for (int s=0; s<Steps; ++s) {
                int slot=s%Stages;
                mbar_wait(mb+8*slot,(s/Stages)&1);
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                if (elect_one()) {
                    uint32_t off=slot*(bytes/16);
#pragma unroll
                    for (int j=0; j<4; ++j) umma(0,da+off+2*j,db+off+(NT ? 2 : 2*chunk)*j,desc,s|j);
                    if (s+Stages<Steps) umma_commit_both(mb+8*(Stages+slot));
                }
            }
            if (elect_one()) umma_commit_both(mb+8*ready);
        }
        __syncwarp();
        mbar_wait(mb+8*done,0);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 0, 512;");
    } else {
        mbar_wait(mb+8*ready,0);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        int x=(warp/4)*32, y=(warp%4)*32;
        uint32_t v[32];
        if constexpr (W==32) k28::read16(y<<16,v);
        else k27::read32((y<<16)+x,v);
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncwarp();
        if (!lane) mbar_arrive(mb+8*done);
        constexpr int stride=W==32 ? 64 : 128;
        auto *dst=reinterpret_cast<uint4 *>(data+warp*4096+lane*stride);
#pragma unroll
        for (int i=0; i<stride/16; ++i)
            dst[i^((lane*stride/128)&(stride/16-1))]=make_uint4(v[4*i],v[4*i+1],v[4*i+2],v[4*i+3]);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (!lane) {
            tma_store(&c,col+x+(y/64)*bw,row+y%64,mem+warp*4096,l2_evict_first());
            store_wait();
        }
    }
}

template<int W, int Stages, int Steps, bool NT=false>
inline bool pair_bind(k27::Kernel &p) {
    constexpr int bytes=(64+W/2)*128*Stages;
    if (cudaFuncSetAttribute(pair_tile<W,Stages,Steps,NT>,cudaFuncAttributeMaxDynamicSharedMemorySize,
                             bytes)!=cudaSuccess) return false;
    p.run=[](const k27::Kernel &t,cudaStream_t stream) {
        constexpr int threads=((W==32 ? 4 : W/16)+2)*32;
        pair_tile<W,Stages,Steps,NT><<<dim3(t.g.cols*2,t.g.rows),threads,bytes,stream>>>(t.a,t.b,t.c);
    };
    return true;
}

template<int W>
inline bool try_pair(k27::Kernel &p,const __nv_bfloat16 *a,const __nv_bfloat16 *b,float *c,int m,int k,int n,bool nt=false) {
    if (n%8 || k%8) return false;
    p.g=k27::grid(m,k,n,1,W,148);
    p.a=map_2d(a,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,m,k,64,64);
    p.b=map_2d(b,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,nt ? n : k,nt ? k : n,64,W>128 ? 64 : W/2);
    p.c=map_2d(c,CU_TENSOR_MAP_DATA_TYPE_FLOAT32,m,n,32,W==32 ? 16 : 32);
    if (nt) return W==128 && p.g.steps==32 && pair_bind<128,10,32,true>(p);
    if (p.g.steps==8) return pair_bind<W,8,8>(p);
    if constexpr (W==32) {
        if (p.g.steps==16) return pair_bind<W,16,16>(p);
    }
    if constexpr (W==128) {
        if (p.g.steps==16) return pair_bind<W,14,16>(p);
        if (p.g.steps==64) return pair_bind<W,10,64>(p);
    }
    return false;
}
} // namespace k31
