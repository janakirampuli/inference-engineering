#pragma once
#include "columns.h"
#include "k27.cuh"

namespace k27 {

// Bind one set of row-major buffers. Pass k26::l2_groups(sms / 2) once per device
// if desired. A handle owns its plan and must be used on one stream at a time.
struct Gemm {
    Kernel compact{};
    k26::Gemm general;
    k26::Maps maps{};
    Path path = Path::original;

    Gemm() = default;
    Gemm(const Gemm &) = delete;
    Gemm &operator=(const Gemm &) = delete;
    ~Gemm() { k26::gemm_free(general); }

    bool init(const __nv_bfloat16 *a, const __nv_bfloat16 *b, float *c, int m, int k, int n,
              bool nt, const std::vector<std::vector<int>> &groups, std::string *why) {
        if (compact.run || general.d_plan) {
            if (why) *why = "already initialized";
            return false;
        }
        if (m < 1 || k < 1 || n < 1 || k % 8 || n % (nt ? 4 : 8) || !a || !b || !c ||
            ((uintptr_t(a) | uintptr_t(b) | uintptr_t(c)) & 15) ||
            m > 65535 * 128 || n > 65535 * 128 || k > 64 * ((1 << 20) - 1) ||
            (long(m) + 127) / 128 * ((long(n) + 31) / 32) > 2147483647) {
            if (why) *why = "invalid dimensions or alignment for the tensor maps";
            return false;
        }
        k26::Options o;
        o.sms = k26::device_sms();
        o.groups = groups;
        path = choose(m,k,n,nt,o.sms);
        if (path != Path::mixed && path != Path::original) {
            bool ok = false;
            switch (path) {
                case Path::slim32: ok = setup<1,32,false,true>(compact,a,b,c,m,k,n,o.sms); break;
                case Path::slim64: ok = setup<1,64,false,true>(compact,a,b,c,m,k,n,o.sms); break;
                case Path::nt144: ok = setup<2,144,true,true>(compact,a,b,c,m,k,n,o.sms); break;
                case Path::pair128: ok = setup<2,128,false>(compact,a,b,c,m,k,n,o.sms); break;
                case Path::direct: ok = setup<2,256,false,false,false,1>(compact,a,b,c,m,k,n,o.sms); break;
                default: break;
            }
            if (!ok && why) *why = "compact kernel setup failed";
            return ok;
        }

        int steps = (k + 63) / 64;
        int gap = steps <= 16 ? steps : (steps + 1) / 2;
        if (path == Path::mixed && columns(m,k,n,o,general.plan,false,gap,why)) {
            if (!k26::gemm_upload(general,nt,why)) return false;
            if (steps <= 12)
                general.args.stagger = general.args.pace = general.args.defer = 0;
        } else {
            path = Path::original;
            if (!k26::gemm_init(general,m,n,k,nt,o,why)) return false;
        }
        maps = k26::make_maps(a,b,c,m,n,k,nt);
        return true;
    }

    void run(cudaStream_t stream = 0) {
        if (compact.run) compact.run(compact,stream);
        else k26::gemm_launch(general,maps,stream);
    }
};
} // namespace k27
