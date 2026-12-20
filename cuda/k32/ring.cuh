#pragma once
#include "../k28/short.cuh"

namespace k32 {
using namespace k26;

// A pair of SMs computes one tile. Narrow tiles group two K slices
// under one input barrier and one release from the tensor core.
template<int H, int W, bool NT, int Stages, int Group, bool Packed=false, int RowBand=1,
         int Loaders=0, int Fixed=0>
__global__ void __cluster_dims__(2,1,1)
ring(const __grid_constant__ CUtensorMap a, const __grid_constant__ CUtensorMap b,
     const __grid_constant__ CUtensorMap c, const __grid_constant__ CUtensorMap tail, int steps) {
    constexpr int rows=H/2, bw=W/2, bytes=(rows+bw)*128*Group;
    constexpr int width=H==128 ? bw : W, writers=4;
    constexpr int boxes=((width+31)/32)*writers;
    constexpr int ready=2*Stages, done=ready+1;
    // K36 has one leader count the transfers for both CTAs. The second
    // loader, when present, issues B in parallel with the A warp.
    constexpr bool dual=Loaders==2, once=Loaders!=0;
    constexpr int unroll=Loaders || (Packed && W==64) ? 2 : 1;
    static_assert(Loaders>=0 && Loaders<=2 && Fixed%Group==0 && !(Packed && Loaders));
    if constexpr (Fixed) steps=Fixed;
    // This K33 specialization is only dispatched for K=7168.
    if constexpr (Packed && W==64) steps=7168/64;
    static_assert((H==128 || H==256) && (NT || W%128==0) && width%16==0);
    static_assert(Stages*bytes<=224*1024 && Stages*bytes>=boxes*4096 && done<32);
    extern __shared__ __align__(1024) unsigned char data[];
    __shared__ uint64_t barriers[done+1];
    __shared__ uint32_t base;
    uint32_t mem=__cvta_generic_to_shared(data), mb=__cvta_generic_to_shared(barriers);
    int warp=threadIdx.x/32, lane=threadIdx.x%32;
    // Pairs next to each other in a band read the same columns of B.
    int rank=blockIdx.x%2, col=(blockIdx.x/(2*RowBand))*W;
    int row=(blockIdx.y*RowBand+blockIdx.x/2%RowBand)*H+rank*rows;
    if (!threadIdx.x)
        asm volatile("prefetch.tensormap [%0]; prefetch.tensormap [%1]; prefetch.tensormap [%2];"
                     :: "l"(&a),"l"(&b),"l"(&c));
    if (warp==writers && lane<=done) {
        // The peer signals its TMEM allocation on the first phase of slot zero only.
        mbar_init(mb+8*lane,lane<Stages ? (Loaders ? 1 : 2)+int(lane==0) : lane==done ? writers : 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    cluster_arrive();
    cluster_wait();
    if (warp==writers || (dual && warp==writers+2)) {
        uint32_t full=in_block0(mb);
        int slot=0, phase=1;
        bool left=warp==writers;
        if (once && !elect_one()) return;
#pragma unroll (unroll)
        for (int s=0; s<steps; s+=Group) {
            if (!Fixed || s>=Stages*Group) mbar_wait(mb+8*(Stages+slot),phase);
            if (once || elect_one()) {
                uint32_t bar=full+8*slot, dst=mem+slot*bytes;
                if (!Loaders || (!rank && left))
                    asm volatile("mbarrier.arrive.expect_tx.shared::cluster.b64 _, [%0], %1;"
                                 :: "r"(bar), "r"(Loaders ? 2*bytes : bytes) : "memory");
                if constexpr (Packed) {
                    // K33 maps the two K slices into one 3D copy per operand.
                    static_assert(NT && H==128 && (W==64 || W==128) && Group==2);
                    auto copy=[&](uint32_t d,const CUtensorMap *map,int y) {
                        asm volatile("cp.async.bulk.tensor.3d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes "
                                     "[%0], [%1, {0, %2, %3}], [%4];"
                                     :: "r"(d),"l"(map),"r"(y),"r"(s),"r"(bar) : "memory");
                    };
                    if (W==128) copy(dst,&a,row);
                    copy(dst+rows*128*Group,&b,col+rank*bw);
                    if (W==64) copy(dst,&a,row);
                } else {
#pragma unroll
                    for (int j=0; j<Group; ++j) {
                        if (left) k27::load<2>(dst+j*rows*128,&a,(s+j)*64,row,bar);
                        if (dual && left) continue;
                        uint32_t right=dst+rows*128*Group+j*bw*128;
                        if constexpr (NT) k27::load<2>(right,&b,(s+j)*64,col+rank*bw,bar);
                        else {
#pragma unroll
                            for (int z=0; z<bw; z+=64)
                                k27::load<2>(right+z*128,&b,col+rank*bw+z,(s+j)*64,bar);
                        }
                    }
                }
            }
            if (++slot==Stages) slot=0,phase^=1;
        }
    } else if (warp==writers+1) {
        uint32_t ptr=__cvta_generic_to_shared(&base);
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(ptr));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
        if (rank && !lane)
            asm volatile("mbarrier.arrive_drop.shared::cluster.b64 _, [%0];" :: "r"(in_block0(mb)) : "memory");
        if (!rank) {
            const uint64_t da=smem_desc(mem,16,1024);
            const uint64_t db=smem_desc(mem+rows*128*Group,NT ? 16 : 8192,1024);
            constexpr uint32_t desc=(1u<<4)|(1u<<7)|(1u<<10)|(!NT<<16)|((W/8)<<17)|((H/16)<<24);
            int slot=0, phase=0;
#pragma unroll (unroll)
            for (int s=0; s<steps; s+=Group) {
                mbar_wait(mb+8*slot,phase);
                asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                if (elect_one()) {
                    uint32_t off=slot*(bytes/16);
#pragma unroll
                    for (int j=0; j<4*Group; ++j) {
                        int x=(j/4)*rows*8+2*(j%4);
                        int y=(j/4)*bw*8+(NT ? 2 : 128)*(j%4);
                        umma(0,da+off+x,db+off+y,desc,s|j);
                    }
                    if (!Fixed || s+Group*Stages<steps) umma_commit_both(mb+8*(Stages+slot));
                }
                if (++slot==Stages) slot=0,phase^=1;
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
        // All inputs have been consumed. Each store gets its own 4 KiB box.
#pragma unroll
        for (int x=0; x<width; x+=32) {
            int y=warp*32, box=x/32*writers+warp;
            bool half=x+32>width;
            int stride=half ? 64 : 128;
            uint32_t v[32];
            if (half) k28::read16((y<<16)+x,v);
            else k27::read32((y<<16)+x,v);
            auto *dst=reinterpret_cast<uint4 *>(data+box*4096+lane*stride);
#pragma unroll
            for (int i=0; i<8; ++i)
                if (i<stride/16) dst[i^((lane*stride/128)&(stride/16-1))]=make_uint4(v[4*i],v[4*i+1],v[4*i+2],v[4*i+3]);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (!lane) tma_store(half ? &tail : &c,col+x+(y/rows)*bw,row+y%rows,mem+box*4096,l2_evict_first());
        }
        asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
        __syncwarp();
        if (!lane) {
            mbar_arrive(mb+8*done);
            store_wait();
        }
    }
}

template<int H, int W, bool NT, int RowBand=1, int Loaders=0, int Fixed=0>
inline bool bind(k27::Kernel &p) {
    constexpr int group=W==128 || (Fixed && W==64) ? 2 : 1, stages=(224*1024)/((H+W)*64*group);
    constexpr int bytes=(H+W)*64*stages*group;
    if (p.g.steps%group || p.g.rows%RowBand || (Fixed && p.g.steps!=Fixed)) return false;
    if (cudaFuncSetAttribute(ring<H,W,NT,stages,group,false,RowBand,Loaders,Fixed>,cudaFuncAttributeMaxDynamicSharedMemorySize,
                             bytes)!=cudaSuccess) return false;
    p.run=[](const k27::Kernel &t,cudaStream_t s) {
        dim3 grid(t.g.cols*2*RowBand,t.g.rows/RowBand);
        ring<H,W,NT,stages,group,false,RowBand,Loaders,Fixed><<<grid,192+32*(Loaders==2),bytes,s>>>
            (t.a,t.b,t.c,t.tail,t.g.steps);
    };
    return true;
}
} // namespace k32
