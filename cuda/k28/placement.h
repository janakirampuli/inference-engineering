#pragma once
#include "../k26/plan26.h"
#include <tuple>

namespace k28 {
// Permute whole queues within one measured L2 group. Preserve all tile, flag,
// and K assignments. Neighboring cluster IDs are only a proxy for locality.
inline bool place(k26::Plan &p, const std::vector<std::vector<int>> &groups, bool by_b,
                  int stride, std::string *why) {
    if (p.per() != 2 || groups.empty() || stride < 1) return false;
    const auto src = p.c;
    for (const auto &list : groups) {
        auto order = list;
        auto key = [&](int i) {
            const auto &q = src[i];
            if (q.empty()) return std::make_tuple(~0u,0u,0u,0u);
            const auto &head = q.front(), &next = q.size() > 1 ? q[1] : head;
            return std::make_tuple(by_b ? head.col : head.row, head.k0,
                                   by_b ? next.col : next.row, next.k0);
        };
        std::stable_sort(order.begin(),order.end(),[&](int i,int j) { return key(i) < key(j); });
        size_t i = 0;
        for (int start = 0; start < stride; ++start)
            for (size_t j = start; j < list.size(); j += stride)
                p.c[list[j]] = src[order[i++]];
    }
    return k26::check_plan(p,why);
}
} // namespace k28
