#pragma once
#include "../k35/gemm.cuh"

namespace k36 {
bool select(k32::Shared &,k31::Warp &,const k31::BF *,const k31::BF *,float *,int,int,int,bool);

struct Gemm : k35::Gemm {
    bool selected=false;

    bool init(const k31::BF *a,const k31::BF *b,float *c,int m,int k,int n,bool nt,
              const std::vector<std::vector<int>> &groups,std::string *why) {
        if (fast.run || pair.run || warp.run || compact.run || previous.compact.run || previous.general.d_plan) {
            if (why) *why="already initialized";
            return false;
        }
        if (a && b && c && !((uintptr_t(a)|uintptr_t(b)|uintptr_t(c))&15) && k26::device_sms()==148 &&
            select(pair,warp,a,b,c,m,k,n,nt)) {
            selected=true;
            return true;
        }
        return k35::Gemm::init(a,b,c,m,k,n,nt,groups,why);
    }
};
} // namespace k36
