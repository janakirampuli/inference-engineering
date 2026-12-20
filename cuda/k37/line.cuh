#pragma once
#include "../k28/short.cuh"

namespace k37 {
using namespace k26;
using BF=__nv_bfloat16;

__device__ __forceinline__ void read8(uint32_t addr,uint32_t *v) {
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(v[0]),"=r"(v[1]),"=r"(v[2]),"=r"(v[3]),"=r"(v[4]),"=r"(v[5]),"=r"(v[6]),"=r"(v[7])
        : "r"(addr));
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
}

// Two 64-wide slices per barrier. For K=7168 unroll one entire ring.
template<int W,int Steps>
__global__ void __cluster_dims__(2,1,1)
line(const __grid_constant__ CUtensorMap a,const __grid_constant__ CUtensorMap b,
     const __grid_constant__ CUtensorMap c,const __grid_constant__ CUtensorMap tail) {
    constexpr int bw=W/2, bytes=(64+bw)*256, groups=Steps/2;
    constexpr int slots=224*1024/bytes, ready=2*slots, done=ready+1;
    constexpr int unroll=Steps==112 ? slots : 2;
    static_assert((W==112 && Steps==32) || (W==64 && Steps==112));
    extern __shared__ __align__(1024) unsigned char data[];
    __shared__ uint64_t bars[done+1];
    __shared__ uint32_t base;
    uint32_t mem=__cvta_generic_to_shared(data), mb=__cvta_generic_to_shared(bars);
    int warp=threadIdx.x/32,lane=threadIdx.x%32;
    int side=blockIdx.x%2,row=side*64,col=blockIdx.x/2*W;
    if (!threadIdx.x)
        asm volatile("prefetch.tensormap [%0]; prefetch.tensormap [%1]; prefetch.tensormap [%2];"
                     :: "l"(&a),"l"(&b),"l"(&c));
    if (warp==4 && lane<=done) {
        mbar_init(mb+8*lane,lane==done ? 4 : 1+int(!lane));
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    cluster_arrive();
    cluster_wait();
    int slot=0,phase=0;
    if (warp==4) {
        uint32_t full=in_block0(mb);
        if (elect_one()) {
#pragma unroll (unroll)
            for (int i=0;i<groups;++i) {
                if (i>=slots) mbar_wait(mb+8*(slots+slot),phase^1);
                uint32_t bar=full+8*slot,dst=mem+slot*bytes;
                if (!side)
                    asm volatile("mbarrier.arrive.expect_tx.shared::cluster.b64 _, [%0], %1;"
                                 :: "r"(bar),"r"(2*bytes) : "memory");
#pragma unroll
                for (int j=0;j<2;++j) {
                    k27::load<2>(dst+16384+j*bw*128,&b,(2*i+j)*64,col+side*bw,bar);
                    k27::load<2>(dst+j*8192,&a,(2*i+j)*64,row,bar);
                }
                if (++slot==slots) slot=0,phase^=1;
            }
        }
    } else if (warp==5) {
        uint32_t ptr=__cvta_generic_to_shared(&base);
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(ptr));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
        if (side && !lane)
            asm volatile("mbarrier.arrive_drop.shared::cluster.b64 _, [%0];" :: "r"(in_block0(mb)) : "memory");
        if (!side) {
            const uint64_t da=smem_desc(mem,16,1024),db=smem_desc(mem+16384,16,1024);
            constexpr uint32_t desc=(1u<<4)|(1u<<7)|(1u<<10)|((W/8)<<17)|(8u<<24);
#pragma unroll (unroll)
            for (int i=0;i<groups;++i) {
                mbar_wait(mb+8*slot,phase);
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                if (elect_one()) {
                    uint32_t off=slot*(bytes/16);
#pragma unroll
                    for (int j=0;j<8;++j)
                        umma(0,da+off+(j/4)*512+2*(j%4),db+off+(j/4)*bw*8+2*(j%4),desc,i|j);
                    if (i+slots<groups) umma_commit_both(mb+8*(slots+slot));
                }
                if (++slot==slots) slot=0,phase^=1;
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
        int y=warp*32,r=row+y%64,x=col+y/64*bw;
        constexpr int piece=bw==32 ? 32 : 16;
#pragma unroll
        for (int i=0;i<bw;i+=piece) {
            int size=i+piece>bw ? 8 : piece;
            uint32_t v[piece];
            if (size==8) read8((y<<16)+i,v);
            else if (size==16) k28::read16((y<<16)+i,v);
            else k27::read32((y<<16)+i,v);
            int pos=(i*4+warp*size)*128;
            auto *dst=reinterpret_cast<uint4 *>(data+pos+lane*size*4);
#pragma unroll
            for (int j=0;j<piece/4;++j) if (j<size/4)
                dst[j^((lane*size/32)&(size/4-1))]=make_uint4(v[4*j],v[4*j+1],v[4*j+2],v[4*j+3]);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (!lane) tma_store(size==8 ? &tail : &c,x+i,r,mem+pos,l2_evict_first());
        }
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncwarp();
        if (!lane) {
            mbar_arrive(mb+8*done);
            store_wait();
        }
    }
}

inline bool input(CUtensorMap &t,const BF* ptr,int k,int rows,int h) {
    cuuint64_t dims[]={(unsigned)k,(unsigned)rows},strides[]={(unsigned)k*2};
    cuuint32_t box[]={64,(unsigned)h},es[]={1,1};
    return cuTensorMapEncodeTiled(&t,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,const_cast<BF*>(ptr),dims,strides,box,es,
        CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)==CUDA_SUCCESS;
}

template<int W,int Steps>
inline bool setup_line(k27::Kernel &p,const BF*a,const BF*b,float*c) {
    constexpr int k=Steps*64,n=64*W;
    if (!input(p.a,a,k,128,64) || !input(p.b,b,k,n,W/2)) return false;
    p.c=map_2d(c,CU_TENSOR_MAP_DATA_TYPE_FLOAT32,128,n,32,W==64 ? 32 : 16);
    p.tail=map_2d(c,CU_TENSOR_MAP_DATA_TYPE_FLOAT32,128,n,32,8);
    constexpr int smem=224*1024;
    if (cudaFuncSetAttribute(line<W,Steps>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem)!=cudaSuccess) return false;
    p.run=[](const k27::Kernel &t,cudaStream_t s) {
        line<W,Steps><<<128,192,smem,s>>>(t.a,t.b,t.c,t.tail);
    };
    return true;
}
} // namespace k37
