#pragma once
#include "../k30/gemm.cuh"
#include "choose.h"
#include "pair.cuh"
#include "warp.cuh"

namespace k31 {
struct Gemm : k30::Gemm {
    Warp warp{};
    Path selected=Path::previous;

    bool init(const BF *a, const BF *b, float *c, int m, int k, int n,
              bool nt, const std::vector<std::vector<int>> &groups, std::string *why) {
        if (warp.run || compact.run || previous.compact.run || previous.general.d_plan) {
            if (why) *why="already initialized";
            return false;
        }
        if (!a || !b || !c || ((uintptr_t(a)|uintptr_t(b)|uintptr_t(c))&15)) {
            if (why) *why="expected non-null, 16-byte aligned buffers";
            return false;
        }
        selected=choose(m,k,n,nt,k26::device_sms());
        bool ok=false;
        switch (selected) {
            case Path::previous:
                return k30::Gemm::init(a,b,c,m,k,n,nt,groups,why);
            case Path::tiny8:
                warp={a,b,c,m,n};
                warp.run=[](const Warp &t,cudaStream_t s) { tiny<<<1,32,0,s>>>(t.a,t.b,t.c); };
                return true;
            case Path::warp:
                warp={a,b,c,m,n};
                if (k==128) warp.run=launch_warp<32,16,128>;
                else if (k==256) warp.run=launch_warp<32,16,256>;
                else warp.run=launch_warp<64,32,200>;
                return true;
            case Path::pair32: ok=try_pair<32>(compact,a,b,c,m,k,n); break;
            case Path::pair128: ok=try_pair<128>(compact,a,b,c,m,k,n,nt); break;
            case Path::pair256: ok=try_pair<256>(compact,a,b,c,m,k,n); break;
        }
        if (!ok && why) *why="K31 pair setup failed";
        return ok;
    }

    void run(cudaStream_t stream=0) {
        if (warp.run) warp.run(warp,stream);
        else k30::Gemm::run(stream);
    }
};
} // namespace k31
