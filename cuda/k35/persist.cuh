#pragma once
#include "../k27/k27.cuh"

namespace k35 {
using namespace k26;

// Each of 74 SM pairs owns every 74th output tile. Keep the input ring
// running across tile boundaries, alternating the two halves of TMEM.
constexpr int W=224, Stages=7, Writers=4, Pause=800;
constexpr int bytes=(128+W/2)*128, shared=Stages*bytes+Writers*4096;
template<int Steps>
__global__ void __cluster_dims__(2,1,1)
persist(const __grid_constant__ CUtensorMap a,const __grid_constant__ CUtensorMap b,
        const __grid_constant__ CUtensorMap c) {
    constexpr int ready=2*Stages, used=ready+2, done=used+2;
    static_assert(shared==226*1024 && W*512<=Stages*bytes);
    extern __shared__ __align__(1024) unsigned char data[];
    __shared__ uint64_t bars[done+1];
    __shared__ uint32_t base;
    uint32_t mem=__cvta_generic_to_shared(data), mb=__cvta_generic_to_shared(bars);
    int warp=threadIdx.x/32, lane=threadIdx.x%32, rank=blockIdx.x%2;
    int first=blockIdx.x/2, count=1+(16*32-1-first)/74;
    auto coord=[&](int t) {
        int tile=first+74*t;
        return make_int2((tile/32)*256+rank*128,(tile%32)*W);
    };
    if (!threadIdx.x)
        asm volatile("prefetch.tensormap [%0]; prefetch.tensormap [%1]; prefetch.tensormap [%2];"
                     :: "l"(&a),"l"(&b),"l"(&c));
    if (warp==Writers && lane<=done) {
        int arrivals=lane<Stages ? 2+int(lane==0) : lane==done ? Writers : lane>=used ? 2*Writers : 1;
        mbar_init(mb+8*lane,arrivals);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    cluster_arrive();
    cluster_wait();
    int slot=0, phase=0;
    if (warp==Writers) {
        uint32_t full=in_block0(mb);
        for (int t=0;t<count;++t) {
            int2 rc=coord(t);
#pragma unroll 1
            for (int s=0;s<Steps;++s) {
                mbar_wait(mb+8*(Stages+slot),phase^1);
                if (elect_one()) {
                    uint32_t bar=full+8*slot,dst=mem+slot*bytes;
                    asm volatile("mbarrier.arrive.expect_tx.shared::cluster.b64 _, [%0], %1;"
                                 :: "r"(bar),"r"(bytes) : "memory");
                    k27::load<2>(dst,&a,s*64,rc.x,bar);
                    k27::load<2>(dst+16384,&b,s*64,rc.y+rank*(W/2),bar);
                }
                if (++slot==Stages) slot=0,phase^=1;
            }
        }
    } else if (warp==Writers+1) {
        uint32_t ptr=__cvta_generic_to_shared(&base);
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(ptr));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
        // Rank zero waits for its peer's TMEM allocation on the first load only.
        if (rank && !lane)
            asm volatile("mbarrier.arrive_drop.shared::cluster.b64 _, [%0];" :: "r"(in_block0(mb)) : "memory");
        if (!rank) {
            const uint64_t da=smem_desc(mem,16,1024), db=smem_desc(mem+16384,16,1024);
            constexpr uint32_t desc=(1u<<4)|(1u<<7)|(1u<<10)|((W/8)<<17)|(16u<<24);
            for (int t=0;t<count;++t) {
                if (t>=2) mbar_wait(mb+8*(used+t%2),(t/2-1)&1);
#pragma unroll 1
                for (int s=0;s<Steps;++s) {
                    mbar_wait(mb+8*slot,phase);
                    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                    if (elect_one()) {
                        uint32_t off=slot*(bytes/16);
#pragma unroll
                        for (int j=0;j<4;++j) umma((t%2)*256,da+off+2*j,db+off+2*j,desc,s|j);
                        umma_commit_both(mb+8*(Stages+slot));
                    }
                    if (++slot==Stages) slot=0,phase^=1;
                }
                if (elect_one()) umma_commit_both(mb+8*(ready+t%2));
            }
        }
        __syncwarp();
        mbar_wait(mb+8*done,0);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 0, 512;");
    } else {
        int y=warp*32;
        for (int t=0;t<count;++t) {
            int2 rc=coord(t);
            bool last=t+1==count;
            mbar_wait(mb+8*(ready+t%2),(t/2)&1);
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            if (!last && warp) __nanosleep(Pause*warp/Writers);
#pragma unroll
            for (int j=0;j<W/32;++j) {
                int box=j*Writers+warp,x=j*32;
                uint32_t v[32];
                k27::read32((y<<16)+(t%2)*256+x,v);
                // On the last tile the output may reuse all input storage.
                uint32_t pos=last ? box*4096 : Stages*bytes+warp*4096;
                if (!lane && (!last || !j)) store_wait();
                __syncwarp();
                auto *dst=reinterpret_cast<uint4 *>(data+pos+lane*128);
#pragma unroll
                for (int i=0;i<8;++i)
                    dst[i^(lane&7)]=make_uint4(v[4*i],v[4*i+1],v[4*i+2],v[4*i+3]);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncwarp();
                if (!lane) tma_store(&c,rc.y+x,rc.x+y,mem+pos,l2_evict_first());
                if (!last && x+32<W) __nanosleep(Pause);
            }
            asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
            __syncwarp();
            if (!lane) {
                if (last) mbar_arrive(mb+8*done);
                else if (t+2<count) mbar_arrive_block0(mb+8*(used+t%2));
            }
        }
        if (!lane) store_wait();
    }
}

template<int Steps>
inline bool setup(k27::Kernel &p,const __nv_bfloat16 *a,const __nv_bfloat16 *b,float *c) {
    static_assert(Steps==32 || Steps==256);
    p.a=map_2d(a,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,4096,Steps*64,128,64);
    p.b=map_2d(b,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,7168,Steps*64,W/2,64);
    p.c=map_2d(c,CU_TENSOR_MAP_DATA_TYPE_FLOAT32,4096,7168,32,32);
    if (cudaFuncSetAttribute(persist<Steps>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,shared)!=cudaSuccess) return false;
    p.run=[](const k27::Kernel &q,cudaStream_t stream) {
        persist<Steps><<<148,(Writers+2)*32,shared,stream>>>(q.a,q.b,q.c);
    };
    return true;
}
} // namespace k35
