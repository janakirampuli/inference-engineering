#pragma once
#include "../k26/plan26.h"

namespace k27 {
// Keep K26's L2 grouping and row order, but divide shared tiles along N.
// A pair of clusters writes disjoint columns, so neither needs partial sums or flags.
inline bool columns(int m, int k, int n, k26::Options o, k26::Plan &p, bool last, int gap, std::string *why) {
    if (m <= 0 || k <= 0 || n <= 0 || n % 256 || gap < 0) return false;
    int clusters = o.clusters ? o.clusters : (o.sms ? o.sms : 148) / 2;
    if (long((m + 255) / 256) * (n / 256) < clusters || o.zero_first == 2) return false;
    o.single = 0;
    o.tile_cols = 256;
    o.deal = 5;
    // The original planner needs two legal K pieces to identify each pair.
    // Replace the temporary lengths below, including for a single K step.
    if (!k26::make_plan(m, n, std::max(k, 512), o, p, why)) return false;
    if (p.deal != 5 || p.slots == 0) return false;
    p.K = k;
    p.num_k = (k + 63) / 64;
    p.slots = 0;
    p.st = {};
    p.gap = std::min(gap, p.num_k);
    for (auto &items : p.c) {
        if (items.empty()) return false;
        auto &head = items.front();
        if (head.flag) {
            head.width = 128;
            if (head.wait()) head.col += 128;
            if (last) std::rotate(items.begin(), items.begin() + 1, items.end());
        }
        for (size_t j = 0; j < items.size(); ++j) {
            auto &v = items[j];
            v.zero = v.flag = 0;
            v.len = p.num_k;
            v.s0 = 0;
            if (j) {
                const auto &prev = items[j - 1];
                bool same_b = prev.col == v.col && prev.width == v.width;
                v.s0 = prev.s0 + (prev.row == v.row || same_b ? p.gap : v.len);
                if (j >= 2) v.s0 = std::max(v.s0, items[j - 2].s0 + v.len);
            }
            v.k0 = v.s0 % v.len;
        }
    }
    return p.packable(why);
}
} // namespace k27
