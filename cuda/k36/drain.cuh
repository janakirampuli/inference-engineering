#pragma once
#include "../k27/k27.cuh"

namespace k36 {
using namespace k26;

// Tail=0 distributes a short first wave over pairs of workers, each
// computing half a tile. Otherwise the last tile stays full width until
// only Tail K steps remain. Its two halves can then finish independently.
template<int Band,int Tail,int Boxes,int Fixed,bool Balance=false>
__global__ void __cluster_dims__(2,1,1)
stream(const __grid_constant__ CUtensorMap a,const __grid_constant__ CUtensorMap b,
       const __grid_constant__ CUtensorMap c,const __grid_constant__ CUtensorMap thin,
       k27::Grid g,int delay) {
    constexpr int stages=6, ready=12, used=14, done=16,Writers=4;
    // With exactly one ring of K left, both halves can use the same A.
    constexpr bool resident=Tail==stages;
    // K37 uses the fixed 4096 x 1536 x 24576 NT layout. Each B tile
    // is contiguous in K, including the two narrower final strips.
    constexpr bool nt=Fixed==1536;
    static_assert(!nt || Tail==8);
    constexpr int unroll=nt ? stages : Fixed ? 2 : 1;
    if constexpr (Fixed) {
        g.steps=Fixed/64;
        g.rows=nt || Fixed==2048 ? 16 : Fixed/256;
        g.cols=nt ? 96 : Fixed==2048 ? 32 : Fixed/256;
    }
    extern __shared__ __align__(1024) unsigned char data[];
    constexpr int second=done+1;
    __shared__ uint64_t bars[second+1];
    __shared__ uint32_t base;
    uint32_t mem=__cvta_generic_to_shared(data), mb=__cvta_generic_to_shared(bars);
    int warp=threadIdx.x/32, lane=threadIdx.x%32, rank=blockIdx.x%2, pair=blockIdx.x/2;
    // K38 gives spare workers one more tile in selected row bands.
    // Eight 224-column tiles cover the same columns as seven full ones.
    constexpr int extra=Balance ? (Fixed==2048 ? 6 : Fixed==6144 ? 16 : 28) : 0;
    constexpr int prefix=extra*8;
    static_assert(!Balance || ((Fixed==2048 || Fixed==6144 || Fixed==7168) &&
                               Tail==8 && Boxes==2 && extra%Band==0));
    int tiles=g.rows*g.cols+extra, cut=Tail ? 0 : tiles%74;
    bool lead=pair<2*cut;
    int count=Tail ? 2+(tiles-1-pair)/74 : tiles/74+int(lead);
    int whole=count-int(Tail!=0);
    auto coord=[&](int t) {
        int tile=Tail ? pair+74*min(t,count-2) :
            (lead && t==0 ? pair/2 : cut+pair+74*(t-int(lead)));
        if constexpr (Balance) {
            if (tile<prefix)
                return make_int2((tile/Band/8*Band+tile%Band)*256+rank*128,tile/Band%8*224);
            // The full tiles cover the columns to the right, then the
            // remaining rows below the narrow tiles. The last tile is full.
            int q=tile-prefix;
            int r=q/Band/(g.cols-7)*Band+q%Band;
            int x=q/Band%(g.cols-7)+7;
            if (q>=g.rows*(g.cols-7)) {
                q-=g.rows*(g.cols-7);
                r=extra+q/Band/7*Band+q%Band;
                x=q/Band%7;
            }
            return make_int2(r*256+rank*128,x*256+128*(t==count-1));
        }
        int r=(tile/Band/g.cols)*Band+tile%Band;
        int x=tile/Band%g.cols;
        int half=Tail ? int(t==count-1) : int(lead && !t && pair%2);
        return make_int2(r*256+rank*128,x*256+half*128);
    };
    auto boundary=[&](int t) {
        if constexpr (!Tail) return lead && !t ? 0 : g.steps;
        return t>=count-2 ? g.steps-Tail : g.steps;
    };
    auto sum_at=[&](int t) {
        if constexpr (!Tail) return t%2*256;
        return min(t,count-2)%2*256+(t==count-1 ? 128 : 0);
    };
    if (!threadIdx.x)
        asm volatile("prefetch.tensormap [%0]; prefetch.tensormap [%1]; prefetch.tensormap [%2];"
                     :: "l"(&a),"l"(&b),"l"(&c));
    if (warp==Writers && lane<=second) {
        int n=lane==0 ? 2 : lane==done ? Writers : lane>=used && lane<done ? 2*Writers : 1;
        mbar_init(mb+8*lane,n);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    cluster_arrive();
    cluster_wait();
    int slot=0, phase=0;
    if (warp==Writers || warp==Writers+2) {
        uint32_t full=in_block0(mb);
        bool left=warp==Writers;
        if (elect_one()) {
            for (int t=0;t<(resident ? whole : count);++t) {
                int2 rc=coord(t);
                int start=t==whole ? g.steps-Tail : 0;
                int split=boundary(t);
#pragma unroll (unroll)
                for (int s=start;s<g.steps;++s) {
                    bool narrow=s>=split;
                    if (!Fixed || t || s>=stages) mbar_wait(mb+8*(stages+slot),phase^1);
                    uint32_t bar=full+8*slot,dst=mem+slot*32768;
                    if (!rank && left)
                        asm volatile("mbarrier.arrive.expect_tx.shared::cluster.b64 _, [%0], %1;"
                                     :: "r"(bar),"r"(narrow && !resident ? 49152 : 65536) : "memory");
                    if (left) k27::load<2>(dst,&a,s*64,rc.x,bar);
                    else {
                        if (Balance && pair+74*t<prefix) {
                            // Each rank consumes 112 columns from two 64-column loads.
                            k27::load<2>(dst+16384,&thin,rc.y+rank*112,s*64,bar);
                            k27::load<2>(dst+24576,&thin,rc.y+rank*112+64,s*64,bar);
                        }
                        else if (nt) k27::load<2>(dst+16384,narrow ? &thin : &b,s*64,rc.y+rank*(narrow ? 64 : 128),bar);
                        else if (narrow && resident)
                            asm volatile("cp.async.bulk.tensor.4d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes "
                                         "[%0], [%1, {0, %2, %3, %4}], [%5];"
                                         :: "r"(dst+16384),"l"(&thin),"r"(s*64),"r"(rank),"r"(rc.y/128),"r"(bar) : "memory");
                        else if (narrow) k27::load<2>(dst+16384,&thin,rc.y+rank*64,s*64,bar);
                        else asm volatile("cp.async.bulk.tensor.3d.cta_group::2.shared::cluster.global.mbarrier::complete_tx::bytes "
                                     "[%0], [%1, {0, %2, %3}], [%4];"
                                     :: "r"(dst+16384),"l"(&b),"r"(s*64),"r"(rc.y/64+rank*2),"r"(bar) : "memory");
                    }
                    if (++slot==stages) slot=0,phase^=1;
                }
            }
        }
    } else if (warp==Writers+1) {
        uint32_t ptr=__cvta_generic_to_shared(&base);
        asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(ptr));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
        if (rank && !lane)
            asm volatile("mbarrier.arrive_drop.shared::cluster.b64 _, [%0];" :: "r"(in_block0(mb)) : "memory");
        if (!rank) {
            const uint64_t da=smem_desc(mem,16,1024), db=smem_desc(mem+16384,nt ? 16 : 8192,1024);
            for (int t=0;t<count;++t) {
                if (t>=2 && t<whole) mbar_wait(mb+8*(used+t%2),(t/2-1)&1);
                int start=t==whole ? g.steps-Tail : 0;
                int split=boundary(t);
                int sum=sum_at(t);
                bool replay=resident && t==whole;
#pragma unroll (unroll)
                for (int s=start;s<g.steps;++s) {
                    uint32_t cols8=s>=split ? 16 : Balance && pair+74*t<prefix ? 28 : 32;
                    uint32_t desc=(1u<<4)|(1u<<7)|(1u<<10)|(!nt<<16)|(cols8<<17)|(16u<<24);
                    if (!replay) mbar_wait(mb+8*slot,phase);
                    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
                    if (elect_one()) {
                        uint32_t off=slot*2048;
#pragma unroll
                        for (int j=0;j<4;++j) umma(sum,da+off+2*j,db+off+(nt ? 2 : 128)*j+(replay ? 512 : 0),desc,s|j);
                        if (!replay && (!Fixed || t+1<(resident ? whole : count) || s+stages<g.steps))
                            umma_commit_both(mb+8*(stages+slot));
                    }
                    if (++slot==stages) slot=0,phase^=1;
                }
                if (elect_one()) umma_commit_both(mb+8*(t==whole ? second : ready+t%2));
            }
        }
        __syncwarp();
        mbar_wait(mb+8*done,0);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 0, 512;");
    } else {
        int y=warp%4*32;
        for (int t=0;t<count;++t) {
            int2 rc=coord(t);
            bool last=t+1==count;
            int nbox=boundary(t)<g.steps ? 16 : Balance && pair+74*t<prefix ? 28 : 32;
            int sum=sum_at(t);
            mbar_wait(mb+8*(t==whole ? second : ready+t%2),t==whole ? 0 : (t/2)&1);
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            bool pace=Tail ? nbox>16 : !last;
            if (pace && warp && delay) __nanosleep(delay*warp/Writers);
#pragma unroll
            for (int j=0;j<32/Writers;++j) {
                int box=j*Writers+warp,x=box/4*32;
                if (box>=nbox) continue;
                uint32_t v[32];
                k27::read32((y<<16)+sum+x,v);
                // Seven stores per warp reverse the order of the two scratch
                // buffers on the next tile. wait_group.read 1 leaves one live.
                int prior=Balance ? min(t,(prefix+73-pair)/74) : 0;
                uint32_t pos=last ? box*4096 : stages*32768+((j+prior)%Boxes*Writers+warp)*4096;
                if (!lane && !last)
                    asm volatile("cp.async.bulk.wait_group.read %0;" :: "n"(Boxes-1) : "memory");
                __syncwarp();
                auto *dst=reinterpret_cast<uint4 *>(data+pos+lane*128);
#pragma unroll
                for (int i=0;i<8;++i)
                    dst[i^(lane&7)]=make_uint4(v[4*i],v[4*i+1],v[4*i+2],v[4*i+3]);
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncwarp();
                if (!lane) tma_store(&c,rc.y+x,rc.x+y,mem+pos,l2_evict_first());
                if (pace && delay && box+Writers<nbox) __nanosleep(delay);
            }
            asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
            __syncwarp();
            if (!lane) {
                if (last) mbar_arrive(mb+8*done);
                else if (t+2<whole) mbar_arrive_block0(mb+8*(used+t%2));
            }
        }
        if (!lane) store_wait();
    }
}

template<int Band,int Tail,int Boxes,int Delay,int Fixed=0,bool Balance=false>
inline bool direct(k27::Kernel &p,const __nv_bfloat16 *a,const __nv_bfloat16 *b,float *c,
                   int m,int k,int n) {
    if (m%(256*Band) || n%256 || k%64) return false;
    constexpr bool nt=Fixed==1536;
    if constexpr (nt) {
        if (m!=4096 || k!=1536 || n!=24576) return false;
    } else if constexpr (Fixed)
        if (k!=Fixed || m!=(Fixed==2048 ? 4096 : Fixed) || n!=(Fixed==2048 ? 8192 : Fixed)) return false;
    p.g=k27::grid(m,k,n,2,256,148);
    if (p.g.steps<=Tail || (!Tail && (p.g.tiles()<74 || p.g.tiles()%74>37))) return false;
    auto maps=make_maps(a,b,c,m,n,k,nt);
    if (!nt && !maps.b_chunks) return false;
    p.a=maps.a; p.b=maps.b; p.c=maps.c; p.tail=maps.b2;
    if constexpr (Tail==6) {
        // Each rank takes one 64-column strip from each half of B.
        cuuint64_t dims[]={64,(unsigned)k,2,(unsigned)n/128}, strides[]={(unsigned)n*2,128,256};
        cuuint32_t box[]={64,64,1,2},es[]={1,1,1,1};
        if (cuTensorMapEncodeTiled(&p.tail,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,4,const_cast<__nv_bfloat16 *>(b),
            dims,strides,box,es,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)!=CUDA_SUCCESS) return false;
    }
    constexpr int bytes=192*1024+4*Boxes*4096;
    static_assert(bytes<=224*1024);
    if (cudaFuncSetAttribute(stream<Band,Tail,Boxes,Fixed,Balance>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,bytes)!=cudaSuccess) return false;
    p.run=[](const k27::Kernel &q,cudaStream_t s) {
        stream<Band,Tail,Boxes,Fixed,Balance><<<2*std::min(q.g.tiles(),74),224,bytes,s>>>
            (q.a,q.b,q.c,q.tail,q.g,Delay);
    };
    return true;
}
} // namespace k36
