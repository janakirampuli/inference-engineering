#pragma once
#include "../k37/gemm.cuh"

namespace k38 {
bool select(k32::Shared &,const k31::BF *,const k31::BF *,float *,int,int,int,bool);

struct Gemm : k37::Gemm {
    bool selected38=false;

    bool init(const k31::BF *a,const k31::BF *b,float *c,int m,int k,int n,bool nt,
              const std::vector<std::vector<int>> &groups,std::string *why) {
        if (fast.run || pair.run || warp.run || compact.run || previous.compact.run || previous.general.d_plan) {
            if (why) *why="already initialized";
            return false;
        }
        if (a && b && c && !((uintptr_t(a)|uintptr_t(b)|uintptr_t(c))&15) && k26::device_sms()==148 &&
            select(pair,a,b,c,m,k,n,nt)) {
            selected38=true;
            return true;
        }
        return k37::Gemm::init(a,b,c,m,k,n,nt,groups,why);
    }
};
} // namespace k38
