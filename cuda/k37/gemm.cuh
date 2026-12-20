#pragma once
#include "../k36/gemm.cuh"

namespace k37 {
bool select(k27::Kernel &,const k31::BF *,const k31::BF *,float *,int,int,int,bool);

struct Gemm : k36::Gemm {
    bool profiled=false;

    bool init(const k31::BF *a,const k31::BF *b,float *c,int m,int k,int n,bool nt,
              const std::vector<std::vector<int>> &groups,std::string *why) {
        if (fast.run || pair.run || warp.run || compact.run || previous.compact.run || previous.general.d_plan) {
            if (why) *why="already initialized";
            return false;
        }
        if (a && b && c && !((uintptr_t(a)|uintptr_t(b)|uintptr_t(c))&15) && k26::device_sms()==148 &&
            select(fast,a,b,c,m,k,n,nt)) {
            profiled=true;
            return true;
        }
        return k36::Gemm::init(a,b,c,m,k,n,nt,groups,why);
    }
};
} // namespace k37
