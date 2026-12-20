#pragma once
#include "choose.h"
#include "short.cuh"
#include "batch.cuh"
#include "../k27/gemm.cuh"

namespace k28 {
// Same layout, lifetime and single-stream contract as k27::Gemm.
struct Gemm {
    DirectKernel compact{};
    k27::Gemm previous;
    Path path = Path::previous;

    bool init(const __nv_bfloat16 *a, const __nv_bfloat16 *b, float *c, int m, int k, int n,
              bool nt, const std::vector<std::vector<int>> &groups, std::string *why) {
        if (compact.run || previous.compact.run || previous.general.d_plan) {
            if (why) *why = "already initialized";
            return false;
        }
        if (!a || !b || !c || ((uintptr_t(a) | uintptr_t(b) | uintptr_t(c)) & 15)) {
            if (why) *why = "expected non-null, 16-byte aligned buffers";
            return false;
        }
        int sms = k26::device_sms();
        path = choose(m,k,n,nt,sms);
        bool ok = false;
        switch (path) {
            case Path::nn16:
                // A full tile can skip staging the result through shared memory.
                if (m%128 == 0 && m <= 256 && n <= 256 && k <= 256 && !(uintptr_t(c) & 31))
                    ok = k28::setup<16,16,true>(compact,a,b,c,m,k,n,sms);
                else
                    ok = k28::setup<16,16>(compact,a,b,c,m,k,n,sms);
                break;
            case Path::nn32:
                ok = k28::setup<32>(compact,a,b,c,m,k,n,sms);
                break;
            case Path::nt192:
                ok = batch_setup<192,1,true,8,200>(compact,a,b,c,m,k,n,sms);
                break;
            case Path::nt224:
                ok = batch_setup<224,1,true>(compact,a,b,c,m,k,n,sms);
                break;
            case Path::previous:
                return previous.init(a,b,c,m,k,n,nt,groups,why);
        }
        if (!ok && why) *why = "K28 tensor map or kernel setup failed";
        return ok;
    }

    void run(cudaStream_t stream = 0) {
        if (compact.run) compact.run(compact,stream);
        else previous.run(stream);
    }
};
} // namespace k28
