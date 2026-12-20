#pragma once
#include "../k27/columns.h"

namespace k30 {
// Move a 128-column tile inside its queue. A later start lets the first
// transfers run alongside full-width MMA. Recompute the overlap after moving it.
inline bool order(k26::Plan &p, k26::Options o, int k, int mode, std::string *why) {
    if (k < 1024 || k%128 || mode < 1 || mode > 9) return false;
    if (mode >= 7 && k >= 3072) {
        if (!k26::make_plan(4096,4096,k,o,p,why)) return false;
    } else if (!k27::columns(4096,k,4096,o,p,false,k/128,why)) return false;
    for (auto &q : p.c) {
        if (q.empty()) return false;
        if (mode >= 7) {
            // Apply one shift to both pieces of a split tile, preserving coverage.
            int group = mode == 7 ? q.front().row/256 :
                        mode == 8 ? q.front().col/256 : q.front().col/256+q.front().row/256;
            for (auto &v : q) v.k0 = (v.k0 + 4*group)%p.num_k;
            continue;
        }
        if (q.front().width != 128) continue;
        if (q.size() != 4) return false;
        int pos = mode <= 2 ? mode : mode == 3 ? (q.front().col/128 & 1)*3 :
                  mode == 4 ? (q.front().row/256 & 3) : mode == 5 ? 1 : 2;
        std::rotate(q.begin(),q.begin()+1,q.begin()+pos+1);
        q[0].s0 = q[0].k0 = 0;
        for (int i=1; i<4; ++i) {
            const auto &a = q[i-1];
            auto &b = q[i];
            int gap = p.num_k/2;
            if (mode >= 5 && i == 1) gap = p.num_k/4;
            bool shared = a.row == b.row || (a.col == b.col && a.width == b.width);
            b.s0 = a.s0 + (shared ? gap : p.num_k);
            if (i >= 2) b.s0 = std::max(b.s0,q[i-2].s0+q[i-2].len);
            b.k0 = b.s0 % p.num_k;
        }
    }
    return p.slots ? k26::check_plan(p,why) : p.packable(why);
}
} // namespace k30
