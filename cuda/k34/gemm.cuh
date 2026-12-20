#pragma once
#include "../k33/gemm.cuh"

namespace k34 {
bool select(k27::Kernel &,const k31::BF *,const k31::BF *,float *,int,int,int);

struct Gemm : k33::Gemm {
    bool split_tile=false;

    bool init(const k31::BF *a,const k31::BF *b,float *c,int m,int k,int n,bool nt,
              const std::vector<std::vector<int>> &groups,std::string *why) {
        if (fast.run || pair.run || warp.run || compact.run || previous.compact.run || previous.general.d_plan) {
            if (why) *why="already initialized";
            return false;
        }
        if (!nt && a && b && c && !((uintptr_t(a)|uintptr_t(b)|uintptr_t(c))&15) &&
            k26::device_sms()==148 && select(fast,a,b,c,m,k,n)) {
            split_tile=true;
            return true;
        }
        return k33::Gemm::init(a,b,c,m,k,n,nt,groups,why);
    }
};
} // namespace k34
