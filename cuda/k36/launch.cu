#include "drain.cuh"
#include "two.cuh"
#include "../k31/warp.cuh"
#include "../k32/share.cuh"
#include "../k34/split.cuh"
#include "../k33/linear.cuh"
#include "../k33/overlap.cuh"

namespace k36 {
using BF=k31::BF;

static bool input(CUtensorMap &map,const BF *p,int m,int n,CUtensorMapL2promotion promotion,int rows=64) {
    cuuint64_t dims[]={(unsigned)n,(unsigned)m}, strides[]={(unsigned)n*2};
    cuuint32_t box[]={64,(unsigned)rows},es[]={1,1};
    return cuTensorMapEncodeTiled(&map,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,2,const_cast<BF *>(p),dims,strides,box,es,
        CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,promotion,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)==CUDA_SUCCESS;
}

__attribute__((visibility("default")))
bool select(k32::Shared &p,k31::Warp &w,const BF *a,const BF *b,float *c,int m,int k,int n,bool nt) {
    if (nt) {
        if (m==4096 && k==7168 && n==2112) return setup_two<8,true,650>(p,a,b,c);
        if (m==128 && k==1536 && n==24576) return k33::setup_linear<192,3>(p,a,b,c);
        if (m==128 && k==512 && n==32768) return k33::setup_linear<224,2>(p,a,b,c);
        if (m==4096 && k==7168 && n==256) {
            p.g=k27::grid(m,k,n,1,128,148);
            if (!input(p.a,a,m,k,CU_TENSOR_MAP_L2_PROMOTION_L2_256B) ||
                !input(p.b,b,n,k,CU_TENSOR_MAP_L2_PROMOTION_L2_256B)) return false;
            p.c=map_2d(c,CU_TENSOR_MAP_DATA_TYPE_FLOAT32,m,n,32,32);
            return k32::bind<128,128,true,8,1,112>(p);
        }
        if (m==4096 && k==7168 && n==576) {
            p.g=k27::grid(m,k,n,2,144,148);
            if (!input(p.a,a,m,k,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,128)) return false;
            p.b=map_2d(b,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,n,k,72,64);
            p.c=map_2d(c,CU_TENSOR_MAP_DATA_TYPE_FLOAT32,m,n,32,32);
            p.tail=map_2d(c,CU_TENSOR_MAP_DATA_TYPE_FLOAT32,m,n,32,16);
            return k32::bind<256,144,true,8,2>(p);
        }
        if (m!=128 || !((k==7168 && n==4096) || (k==2048 && n==7168))) return false;
        int width=k==7168 ? 64 : 128;
        p.g=k27::grid(m,k,n,1,width,148);
        if (!input(p.a,a,m,k,CU_TENSOR_MAP_L2_PROMOTION_L2_256B) ||
            !input(p.b,b,n,k,CU_TENSOR_MAP_L2_PROMOTION_L2_256B,width/2)) return false;
        p.c=map_2d(c,CU_TENSOR_MAP_DATA_TYPE_FLOAT32,m,n,32,32);
        return k==7168 ? k32::bind<128,64,true,1,2,112>(p) : k32::bind<128,128,true,1,2,32>(p);
    }
    if (m==4096 && n==4096 && (k==1536 || k==2048 || k==2560))
        return direct<8,0,1,350>(p,a,b,c,m,k,n);
    if (m==8192 && n==2048 && k==1024) return direct<4,0,2,350>(p,a,b,c,m,k,n);
    if (m==4096 && k==2048 && n==8192) return direct<4,6,2,650,2048>(p,a,b,c,m,k,n);
    if ((k==2048 && m==8192 && n==4096) || (m==n && n==k && k==3072))
        return direct<2,8,2,650>(p,a,b,c,m,k,n);
    if (m==n && n==k) {
        if (k==2560) return k33::setup_overlap<5>(p,a,b,c);
        if (k==6144) return direct<2,8,2,650,6144>(p,a,b,c,m,k,n);
        if (k==7168) return direct<2,8,2,650,7168>(p,a,b,c,m,k,n);
        if (k==8192) return direct<4,10,2,650,8192>(p,a,b,c,m,k,n);
    }

    if (m==2048 && n==2048) {
        if (k==2048) return k34::setup_split<256,256,32,4,2,1,4>(p,a,b,c,m,k,n);
        if (k==4096) return k34::setup_split<256,256,64,4,4,1,4,false,true>(p,a,b,c,m,k,n);
    }
    if (m==1024 && k==256 && n==1896) {
        k27::Kernel tile{};
        if (!k34::setup_split<128,256,4,4,8,2,2>(tile,a,b,c,m,k,n) ||
            !input(tile.a,a,m,k,CU_TENSOR_MAP_L2_PROMOTION_NONE) ||
            !input(tile.b,b,k,n,CU_TENSOR_MAP_L2_PROMOTION_NONE)) return false;
        static_cast<k27::Kernel &>(p)=tile;
        return true;
    }
    if (m==1000 && k==512 && n==1896) return k34::setup_split<128,256,8,4,16,2,4,true,true>(p,a,b,c,m,k,n);
    if (m==512 && k==512 && n==2048) return k34::setup_split<128,128,8,4,16,1,2>(p,a,b,c,m,k,n);
    if (m==300 && k==200 && n==520) {
        w={a,b,c,m,n,k31::launch_warp<32,64,200>};
        return true;
    }
    if (m==n && ((m==1024 && (k==1024 || k==4096 || k==8192)) || (m==1536 && k==1536))) {
        p.g=k27::grid(m,k,n,1,m==1536 ? 256 : 128,148);
        if (!input(p.a,a,m,k,k==1024 ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B : CU_TENSOR_MAP_L2_PROMOTION_L2_256B) ||
            !input(p.b,b,k,n,k==1024 ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B : CU_TENSOR_MAP_L2_PROMOTION_NONE)) return false;
        p.c=map_2d(c,CU_TENSOR_MAP_DATA_TYPE_FLOAT32,m,n,32,32);
        if (k==1536) return k32::bind<128,256,false,4,1,24>(p);
        if (k==1024) return k32::bind<128,128,false,2,2,16>(p);
        return k==4096 ? k32::bind<128,128,false,2,2,64>(p) : k32::bind<128,128,false,2,1,128>(p);
    }
    if ((uintptr_t(c)&31)==0 && ((m==1001 && k==1008 && n==1000) || (m==4096 && k==4096 && n==136))) {
        p.g=k27::grid(m,k,n,1,128,148);
        p.m=m; p.n=n; p.out=c;
        if (n==136) {
            if (!input(p.a,a,m,k,CU_TENSOR_MAP_L2_PROMOTION_L2_256B) ||
                !input(p.b,b,k,n,CU_TENSOR_MAP_L2_PROMOTION_NONE)) return false;
            return k32::share_bind<128,0,1,true>(p);
        }
        if (!input(p.a,a,m,k,CU_TENSOR_MAP_L2_PROMOTION_L2_256B)) return false;
        p.b=map_2d(b,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,k,n,64,64);
        return k32::share_bind<128,0,2,true,16>(p);
    }
    return false;
}
} // namespace k36
