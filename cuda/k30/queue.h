#pragma once
#include "../k26/plan26.h"

namespace k30 {
struct Queues {
    static constexpr int items = 4;
    uint32_t w[74][items*4];
};

inline bool pack(const k26::Plan &p, Queues &result) {
    if (p.per()!=2 || p.clusters!=74 || !p.packable(nullptr)) return false;
    result = {};
    auto words = p.words();
    int stride = p.stride();
    for (int i=0; i<74; ++i) {
        size_t count = p.c[i].size();
        if (count > Queues::items) return false;
        if (!count) continue;
        std::copy_n(words.data()+stride*i+4,4*count,result.w[i]);
        result.w[i][1] |= uint32_t(count-1)<<30;
    }
    return true;
}
} // namespace k30
