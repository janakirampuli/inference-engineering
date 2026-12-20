#pragma once
#include "../k32/gemm.cuh"
#include "../k28/batch.cuh"
#include "linear.cuh"
#include "overlap.cuh"

namespace k33 {
template<int W>
inline bool setup_packed(k27::Kernel &p,const k31::BF *a,const k31::BF *b,float *c,int m,int k,int n) {
    constexpr int stages=W==64 ? 9 : 7,shared=stages*(128+W)*128;
    p.g=k27::grid(m,k,n,1,W,148);
    if (!k28::chunks(p.a,a,m,k,64,2) || !k28::chunks(p.b,b,n,k,W/2,2)) return false;
    p.c=k26::map_2d(c,CU_TENSOR_MAP_DATA_TYPE_FLOAT32,m,n,32,32);
    if (cudaFuncSetAttribute(k32::ring<128,W,true,stages,2,true>,cudaFuncAttributeMaxDynamicSharedMemorySize,
                             shared)!=cudaSuccess) return false;
    p.run=[](const k27::Kernel &t,cudaStream_t s) {
        k32::ring<128,W,true,stages,2,true><<<dim3(t.g.cols*2,t.g.rows),192,shared,s>>>
            (t.a,t.b,t.c,t.tail,t.g.steps);
    };
    return true;
}

struct Gemm : k32::Gemm {
    k27::Kernel fast{};

    bool init(const k31::BF *a,const k31::BF *b,float *c,int m,int k,int n,bool nt,
              const std::vector<std::vector<int>> &groups,std::string *why) {
        if (fast.run || pair.run || warp.run || compact.run || previous.compact.run || previous.general.d_plan) {
            if (why) *why="already initialized";
            return false;
        }
        bool cube=!nt && m==2560 && k==2560 && n==2560;
        bool linear=nt && m==128 && k==512 && n==32768;
        bool narrow=nt && m==128 && k==7168 && n==4096;
        bool tall=nt && m==4096 && k==7168 && n==256;
        if (!(cube || linear || narrow || tall) || k26::device_sms()!=148)
            return k32::Gemm::init(a,b,c,m,k,n,nt,groups,why);
        if (!a || !b || !c || ((uintptr_t(a)|uintptr_t(b)|uintptr_t(c))&15)) {
            if (why) *why="expected non-null, 16-byte aligned buffers";
            return false;
        }
        bool ok;
        if (cube) ok=setup_overlap(fast,a,b,c);
        else if (linear) ok=setup_linear(fast,a,b,c);
        else if (narrow) ok=setup_packed<64>(fast,a,b,c,m,k,n);
        else ok=setup_packed<128>(fast,a,b,c,m,k,n);
        if (!ok && why) *why="K33 setup failed";
        return ok;
    }

    void run(cudaStream_t stream=0) {
        if (fast.run) fast.run(fast,stream);
        else k32::Gemm::run(stream);
    }
};
} // namespace k33
