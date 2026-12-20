#pragma once
#include "../k27/k27.cuh"

namespace k34 {
using namespace k26;

// Each pair computes two halves along N. The first result leaves TMEM
// through its own scratch while the second reduction uses the input ring.
template<int H, int W, int Steps, int Writers, int Unroll, int Boxes, int Band=1, bool Reverse=false, bool Leader=false, int Delay=0>
__global__ void __cluster_dims__(2,1,1)
split(const __grid_constant__ CUtensorMap a, const __grid_constant__ CUtensorMap b,
      const __grid_constant__ CUtensorMap c) {
    constexpr int rows=H/2, bw=W/4, sizeA=rows*128, sizeB=bw*128, scratch=Writers*4*Boxes;
    constexpr bool reuse=Steps<=8;
    constexpr int slots=reuse && W==128 ? 2*Steps : 8;
    constexpr int left=reuse ? Steps : slots, part=left*sizeA, end=part+slots*sizeB;
    constexpr int ready=slots==2*Steps ? slots : 2*slots, done=ready+2;
    static_assert((W==128 || W==256) && (H==128 || H==256) && Steps>=4);
    static_assert(slots>0 && done<32 && end+scratch*1024<=224*1024);
    static_assert((rows*bw*2)%(1024*Writers)==0);
    extern __shared__ __align__(1024) unsigned char data[];
    __shared__ uint64_t bars[done+1];
    __shared__ uint32_t base;
    uint32_t mem=__cvta_generic_to_shared(data), mb=__cvta_generic_to_shared(bars);
    int warp=threadIdx.x/32, lane=threadIdx.x%32, rank=blockIdx.x%2;
    int row=(blockIdx.y*Band+blockIdx.x/2%Band)*H+rank*rows, col=blockIdx.x/(2*Band)*W;
    if (!threadIdx.x)
        asm volatile("prefetch.tensormap [%0]; prefetch.tensormap [%1]; prefetch.tensormap [%2];"
                     :: "l"(&a),"l"(&b),"l"(&c));
    if (warp==Writers && lane<=done) {
        mbar_init(mb+8*lane,lane<slots ? (Leader ? 1 : 2)+int(lane==0) : lane==done ? Writers : 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    cluster_arrive();
    cluster_wait();
    if (warp==Writers) {
        uint32_t full=in_block0(mb);
        if (elect_one()) {
#pragma unroll (Unroll)
            for (int s=0; s<2*Steps; ++s) {
                int slot=s%slots, k=s%Steps*64;
                if (s>=slots) mbar_wait(mb+8*(slots+slot),(s/slots-1)&1);
                uint32_t bar=full+8*slot;
                bool load_a=!reuse || s<Steps;
                if (!Leader || !rank)
                    asm volatile("mbarrier.arrive.expect_tx.shared::cluster.b64 _, [%0], %1;"
                                 :: "r"(bar),"r"((Leader ? 2 : 1)*(load_a ? sizeA+sizeB : sizeB)) : "memory");
                // Only the short reductions can keep every slice of A resident.
                if ((reuse!=Reverse) && load_a) k27::load<2>(mem+(s%left)*sizeA,&a,k,row,bar);
                k27::load<2>(mem+part+slot*sizeB,&b,col+(s/Steps)*2*bw+rank*bw,k,bar);
                if ((reuse==Reverse) && load_a) k27::load<2>(mem+(s%left)*sizeA,&a,k,row,bar);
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
            const uint64_t db=bw==64 ? smem_desc(mem+part,8192,1024) :
                (smem_desc(mem+part,4096,512)&~(7ull<<61))|(4ull<<61);
            constexpr uint32_t desc=(1u<<4)|(1u<<7)|(1u<<10)|(1u<<16)|((W/16)<<17)|((H/16)<<24);
#pragma unroll (Unroll)
            for (int s=0; s<2*Steps; ++s) {
                int slot=s%slots;
                mbar_wait(mb+8*slot,(s/slots)&1);
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                if (elect_one()) {
#pragma unroll
                    for (int j=0; j<4; ++j)
                        umma((s/Steps)*256,da+(s%left)*(sizeA/16)+2*j,db+slot*(sizeB/16)+2*bw*j,desc,(s%Steps)|j);
                    if (s+slots<2*Steps) umma_commit_both(mb+8*(slots+slot));
                    if (s%Steps==Steps-1) umma_commit_both(mb+8*(ready+s/Steps));
                }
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
            // Spread the first stores across the second reduction. The
            // final stores have no more input traffic to compete with.
            if (Delay && !t && warp) __nanosleep(Delay*warp/Writers);
#pragma unroll
            for (int j=0; j<rows*bw*2/(1024*Writers); ++j) {
                int box=j*Writers+warp, x=box/4*32;
                uint32_t v[32];
                k27::read32((y<<16)+256*t+x,v);
                uint32_t pos=t ? box*4096 : end+((j%Boxes)*Writers+warp)*4096;
                if (!t && j>=Boxes && !lane)
                    asm volatile("cp.async.bulk.wait_group.read %0;" :: "n"(Boxes-1) : "memory");
                __syncwarp();
                auto *dst=reinterpret_cast<uint4 *>(data+pos+lane*128);
#pragma unroll
                for (int i=0; i<8; ++i)
                    dst[i^(lane&7)]=make_uint4(v[4*i],v[4*i+1],v[4*i+2],v[4*i+3]);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncwarp();
                if (!lane) tma_store(&c,col+x+t*2*bw+(y/rows)*bw,row+y%rows,mem+pos,l2_evict_first());
                if (Delay && !t && j+1<rows*bw*2/(1024*Writers)) __nanosleep(Delay);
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

template<int H, int W, int Steps, int Writers, int Unroll, int Boxes=1, int Band=1, bool Reverse=false, bool Leader=false, int Delay=0>
inline bool setup_split(k27::Kernel &p,const __nv_bfloat16 *a,const __nv_bfloat16 *b,float *c,int m,int k,int n) {
    if (k!=Steps*64 || n%8) return false;
    p.g=k27::grid(m,k,n,H/128,W,148);
    if (p.g.rows%Band) return false;
    p.a=map_2d(a,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,m,k,H/2,64);
    p.b=map_2d(b,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,k,n,64,W/4);
    p.c=map_2d(c,CU_TENSOR_MAP_DATA_TYPE_FLOAT32,m,n,32,32);
    if (cudaFuncSetAttribute(split<H,W,Steps,Writers,Unroll,Boxes,Band,Reverse,Leader,Delay>,cudaFuncAttributeMaxDynamicSharedMemorySize,
                             224*1024)!=cudaSuccess) return false;
    p.run=[](const k27::Kernel &t,cudaStream_t s) {
        split<H,W,Steps,Writers,Unroll,Boxes,Band,Reverse,Leader,Delay><<<dim3(t.g.cols*2*Band,t.g.rows/Band),(Writers+2)*32,224*1024,s>>>
            (t.a,t.b,t.c);
    };
    return true;
}
} // namespace k34
