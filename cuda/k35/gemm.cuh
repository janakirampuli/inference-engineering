#pragma once
#include "../k34/gemm.cuh"
#include "persist.cuh"

namespace k35 {
struct Gemm : k34::Gemm {
    bool tuned=false;

    bool init(const k31::BF *a,const k31::BF *b,float *c,int m,int k,int n,bool nt,
              const std::vector<std::vector<int>> &groups,std::string *why) {
        const bool ring=nt && m==4096 && n==7168 && (k==2048 || k==16384);
        const bool short_k=nt && m==4096 && k==512 && n==32768;
        const bool band=!nt && m==1024 && n==1024 && (k==4096 || k==8192);
        const bool paced=nt ? m==4096 && k==1536 && n==24576 :
            k==2048 && ((m==4096 && n==8192) || (m==8192 && n==4096));
        if (!(ring || short_k || band || paced) || k26::device_sms()!=148)
            return k34::Gemm::init(a,b,c,m,k,n,nt,groups,why);
        if (band) {
            if (!k34::Gemm::init(a,b,c,m,k,n,nt,groups,why)) return false;
            tuned=k32::bind<128,128,false,2>(pair);
            if (!tuned && why) *why="K35 row band setup failed";
            return tuned;
        }
        if (ring) {
            if (fast.run || pair.run || warp.run || compact.run || previous.compact.run || previous.general.d_plan) {
                if (why) *why="already initialized";
                return false;
            }
            if (!a || !b || !c || ((uintptr_t(a)|uintptr_t(b)|uintptr_t(c))&15)) {
                if (why) *why="expected non-null, 16-byte aligned buffers";
                return false;
            }
            tuned=k==2048 ? setup<32>(fast,a,b,c) : setup<256>(fast,a,b,c);
            if (!tuned && why) *why="K35 persistent setup failed";
            return tuned;
        }
        // The three longer products run best with a single tile order across L2 halves.
        const std::vector<std::vector<int>> all;
        if (!k34::Gemm::init(a,b,c,m,k,n,nt,short_k ? groups : all,why)) return false;
        if (previous.general.d_plan) {
            auto &args=previous.general.args;
            args.stagger=0;
            args.pace=short_k ? 0 : 2200;
            if (short_k) args.defer=0;
            tuned=true;
        }
        return true;
    }
};
} // namespace k35
