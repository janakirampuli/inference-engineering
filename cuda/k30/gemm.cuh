#pragma once
#include "../k28/gemm.cuh"
#include "choose.h"
#include "tile.cuh"
#include "queue.cuh"

namespace k30 {
// Keep K28's buffer ownership, layout and stream contract. Its run() already
// dispatches through the compact kernel when one is bound.
struct Gemm : k28::Gemm {
    int columns = 0;
    Queues queues{};
    bool packed = false;

    bool init(const __nv_bfloat16 *a, const __nv_bfloat16 *b, float *c, int m, int k, int n,
              bool nt, const std::vector<std::vector<int>> &groups, std::string *why) {
        if (compact.run || previous.compact.run || previous.general.d_plan) {
            if (why) *why = "already initialized";
            return false;
        }
        int sms = k26::device_sms();
        columns = width(m,k,n,nt,sms);
        if (!columns) {
            if (!k28::Gemm::init(a,b,c,m,k,n,nt,groups,why)) return false;
            bool half = k >= 1024 && k <= 2048 && k%256 == 0 && previous.path == k27::Path::mixed;
            if (!nt && sms == 148 && m == 4096 && n == 4096 && (half || k == 4096))
                packed = prepare(previous.general,queues);
            return true;
        }
        if (!a || !b || !c || ((uintptr_t(a) | uintptr_t(b) | uintptr_t(c)) & 15)) {
            if (why) *why = "expected non-null, 16-byte aligned buffers";
            return false;
        }
        compact.g = k27::grid(m,k,n,1,columns,sms);
        compact.a = map_2d(a,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,m,k,128,64);
        compact.b = map_2d(b,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,k,n,64,64);
        compact.c = map_2d(c,CU_TENSOR_MAP_DATA_TYPE_FLOAT32,m,n,32,32);
        bool ok = false;
        if (columns == 64) ok = bind<64,9,16>(compact);
        else switch (compact.g.steps) {
            case 4: ok = bind<128,6,4>(compact); break;
            case 6: ok = bind<128,6,6>(compact); break;
            case 8: ok = bind<128,6,8>(compact); break;
            case 16: ok = bind<128,7,16>(compact); break;
            case 24: ok = bind<128,7,24>(compact); break;
        }
        if (!ok && why) *why = "K30 tile setup failed";
        return ok;
    }

    void run(cudaStream_t stream = 0) {
        if (packed) enqueue(previous.general,previous.maps,queues,stream);
        else k28::Gemm::run(stream);
    }
};
} // namespace k30
