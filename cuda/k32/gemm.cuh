#pragma once
#include "../k31/gemm.cuh"
#include "choose.h"
#include "share.cuh"

namespace k32 {
struct Gemm : k31::Gemm {
    Shared pair{};

    bool init(const k31::BF *a, const k31::BF *b, float *c, int m, int k, int n,
              bool nt, const std::vector<std::vector<int>> &groups, std::string *why) {
        if (pair.run || warp.run || compact.run || previous.compact.run || previous.general.d_plan) {
            if (why) *why="already initialized";
            return false;
        }
        auto path=k32::choose(m,k,n,nt,k26::device_sms());
        bool direct=path==Path::shareB || path==Path::shareTall;
        if (path==Path::previous || (direct && (uintptr_t(c)&31)))
            return k31::Gemm::init(a,b,c,m,k,n,nt,groups,why);
        if (!a || !b || !c || ((uintptr_t(a)|uintptr_t(b)|uintptr_t(c))&15)) {
            if (why) *why="expected non-null, 16-byte aligned buffers";
            return false;
        }
        int h=path==Path::nn256 || path==Path::nt144 || path==Path::shareTall ? 256 : 128;
        int w=path==Path::nn256 || path==Path::nnWide ? 256 : path==Path::nt144 ? 144 : 128;
        pair.g=k27::grid(m,k,n,h/128,w,148);
        pair.m=m;
        pair.n=n;
        pair.out=c;
        pair.a=k26::map_2d(a,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,m,k,h/2,64);
        pair.b=k26::map_2d(b,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,nt?n:k,nt?k:n,nt?w/2:64,64);
        if (!direct) {
            pair.c=k26::map_2d(c,CU_TENSOR_MAP_DATA_TYPE_FLOAT32,m,n,32,32);
            pair.tail=k26::map_2d(c,CU_TENSOR_MAP_DATA_TYPE_FLOAT32,m,n,32,16);
        }
        bool ok=false;
        switch (path) {
            case Path::shareB: ok=share_bind<128,0>(pair); break;
            case Path::shareTall:
                ok=k==256 ? share_bind<256,4>(pair) : share_bind<256,8>(pair);
                break;
            case Path::nn128: ok=bind<128,128,false>(pair); break;
            case Path::nt128: ok=bind<128,128,true>(pair); break;
            case Path::nn256: ok=bind<256,256,false>(pair); break;
            case Path::nnWide: ok=bind<128,256,false>(pair); break;
            case Path::nt144: ok=bind<256,144,true>(pair); break;
            case Path::previous: break;
        }
        if (!ok && why) *why="K32 setup failed";
        return ok;
    }

    void run(cudaStream_t stream=0) {
        if (pair.run) pair.run(pair,stream);
        else k31::Gemm::run(stream);
    }
};
} // namespace k32
