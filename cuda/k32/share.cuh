#pragma once
#include "ring.cuh"

namespace k32 {
using namespace k26;

__device__ __forceinline__ uint32_t at_rank(uint32_t addr, int rank) {
    uint32_t target;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(target) : "r"(addr),"r"(rank));
    return target;
}

__device__ __forceinline__ void multicast(uint32_t dst, const CUtensorMap *map, int x, int y,
                                          uint32_t bar, uint16_t mask) {
    asm volatile("cp.async.bulk.tensor.2d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster "
                 "[%0], [%1, {%2, %3}], [%4], %5;"
                 :: "r"(dst),"l"(map),"r"(x),"r"(y),"r"(bar),"h"(mask) : "memory");
}
__device__ __forceinline__ void commit_to(uint32_t bar, uint16_t mask) {
    asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
                 :: "r"(bar),"h"(mask) : "memory");
}

// Two pairs alternate sending 64 rows of B to the same side of both
// pairs. For K=256 or 512 the entire input tile fits without reuse.
template<int H, int Steps, int Band=1, bool Leader=false, int Fixed=0>
__global__ void __cluster_dims__(4,1,1)
share(const __grid_constant__ CUtensorMap a, const __grid_constant__ CUtensorMap b,
      int ksteps, float *out, int m, int n) {
    constexpr int rows=H/2, bytes=(rows+64)*128, writers=H/32;
    constexpr int group=2, stages=Steps ? Steps/group : 7;
    constexpr int ready=Steps ? stages : 2*stages, done=ready+1;
    // Fixed may exceed the ring capacity. Steps means all inputs fit.
    static_assert(!Fixed || (!Steps && Fixed%group==0));
    constexpr int unroll=Steps ? stages : Fixed ? 2 : 1;
    const int steps=Steps ? Steps : Fixed ? Fixed : ksteps;
    extern __shared__ __align__(1024) unsigned char data[];
    static_assert(done<32 && Steps%group==0 && stages*group*bytes<=224*1024);
    __shared__ uint64_t bars[done+1];
    __shared__ uint32_t base;
    uint32_t mem=__cvta_generic_to_shared(data), mb=__cvta_generic_to_shared(bars);
    int warp=threadIdx.x/32, lane=threadIdx.x%32;
    int rank=blockIdx.x%4, side=rank%2, y=rank/2;
    int row=(blockIdx.y*Band+blockIdx.x/4%Band)*(2*H)+rank*rows, col=(blockIdx.x/(4*Band))*128;
    if (!threadIdx.x) {
        asm volatile("prefetch.tensormap [%0]; prefetch.tensormap [%1];" :: "l"(&a),"l"(&b));
    }
    if (warp==writers && lane<=done) {
        // Both pairs release every reused slot, even if only one side posts the load count.
        int arrivals=lane<stages ? (Leader ? 1 : 2)+int(lane==0) : lane<ready ? 2 : lane==done ? writers : 1;
        mbar_init(mb+lane*8,arrivals);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    cluster_arrive();
    cluster_wait();
    if (warp==writers) {
        uint32_t full=at_rank(mb,rank-side);
        uint16_t mbits=5<<side;
        int slot=0, phase=1;
        // A fully resident K tile has no waits between loads.
        if constexpr (Steps) {
            if (!elect_one()) return;
        }
#pragma unroll (unroll)
        for (int s=0; s<steps; s+=group) {
            if (s>=group*stages) mbar_wait(mb+8*(stages+slot),phase);
            if (Steps || elect_one()) {
                uint32_t bar=full+8*slot, dst=mem+slot*group*bytes;
                if (!Leader || !side)
                    asm volatile("mbarrier.arrive.expect_tx.shared::cluster.b64 _, [%0], %1;"
                                 :: "r"(bar),"r"((Leader ? 2 : 1)*group*bytes) : "memory");
                int bcol=col+side*64;
#pragma unroll
                for (int j=0; j<group; ++j) {
                    int t=(s+j)*64;
                    uint32_t left=dst+j*bytes;
                    k27::load<2>(left,&a,t,row,bar);
                    if (j==y) multicast(left+rows*128,&b,bcol,t,bar,mbits);
                }
            }
            if (++slot==stages) slot=0,phase^=1;
        }
    } else if (warp==writers+1) {
        uint32_t ptr=__cvta_generic_to_shared(&base);
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(ptr));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
        if (side && !lane) {
            uint32_t target=at_rank(mb,rank-1);
            asm volatile("mbarrier.arrive_drop.shared::cluster.b64 _, [%0];" :: "r"(target) : "memory");
        }
        if (!side) {
            const uint64_t da=smem_desc(mem,16,1024), db=smem_desc(mem+rows*128,8192,1024);
            constexpr uint32_t desc=(1u<<4)|(1u<<7)|(1u<<10)|(1u<<16)|(16u<<17)|((H/16)<<24);
            int slot=0, phase=0;
#pragma unroll (unroll)
            for (int s=0; s<steps; s+=group) {
                mbar_wait(mb+8*slot,phase);
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                if (elect_one()) {
                    uint32_t off=slot*group*(bytes/16);
#pragma unroll
                    for (int j=0; j<4*group; ++j) {
                        int q=off+(j/4)*(bytes/16);
                        umma(0,da+q+2*(j%4),db+q+128*(j%4),desc,s|j);
                    }
                    if (s+group*stages<steps) commit_to(mb+8*(stages+slot),15);
                }
                if (++slot==stages) slot=0,phase^=1;
            }
            if (elect_one()) commit_to(mb+8*ready,3<<rank);
        }
        __syncwarp();
        mbar_wait(mb+8*done,0);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 0, 512;");
    } else {
        mbar_wait(mb+8*ready,0);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        int dy=(warp%4)*32, dx=(warp/4)*64;
        constexpr int cols=64;
        uint32_t v[cols];
#pragma unroll
        for (int i=0; i<cols; i+=32) k27::read32((dy<<16)+dx+i,v+i);
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncwarp();
        if (!lane) mbar_arrive(mb+8*done);
        int r=row+dy%rows+lane, x0=col+dx+(dy/rows)*64;
#pragma unroll
        for (int i=0; i<cols; i+=8) {
            uint64_t u[4];
#pragma unroll
            for (int j=0; j<4; ++j) u[j]=v[i+2*j] | (uint64_t(v[i+2*j+1])<<32);
            if (r<m && x0+i<n)
                asm volatile("st.global.v4.b64 [%0], {%1,%2,%3,%4};"
                             :: "l"(out+r*n+x0+i),"l"(u[0]),"l"(u[1]),"l"(u[2]),"l"(u[3]) : "memory");
        }
    }
}

struct Shared : k27::Kernel {
    float *out;
    int m,n;
};

template<int H, int Steps, int Band=1, bool Leader=false, int Fixed=0>
inline bool share_bind(Shared &p) {
    constexpr int bytes=Steps ? Steps*(H+128)*64 : 224*1024;
    if (Steps && p.g.steps!=Steps) return false;
    if (Fixed && p.g.steps!=Fixed) return false;
    if (p.g.rows%(2*Band) || p.g.steps%2 || p.n%8 || (uintptr_t(p.out)&31)) return false;
    if (cudaFuncSetAttribute(share<H,Steps,Band,Leader,Fixed>,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes)
        !=cudaSuccess) return false;
    p.run=[](const k27::Kernel &k,cudaStream_t s) {
        auto &t=static_cast<const Shared &>(k);
        share<H,Steps,Band,Leader,Fixed><<<dim3(t.g.cols*4*Band,t.g.rows/(2*Band)),H+64,bytes,s>>>
            (t.a,t.b,t.g.steps,t.out,t.m,t.n);
    };
    return true;
}
} // namespace k32
