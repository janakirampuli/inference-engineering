#include "order.h"
#include <cassert>
#include <cstdio>
#include <numeric>
#include <random>

int main() {
    std::mt19937 rng(4096);
    k26::Options o;
    o.sms = 148;
    std::vector<int> ids(74);
    std::iota(ids.begin(),ids.end(),0);
    int plans = 0;
    for (int groups=0; groups<8; ++groups) {
        if (groups) {
            std::shuffle(ids.begin(),ids.end(),rng);
            o.groups = {{ids.begin(),ids.begin()+37},{ids.begin()+37,ids.end()}};
        }
        for (int k : {1024,1536,2048,2560,3072,4096,6144}) {
            for (int mode=1; mode<=9; ++mode) {
                k26::Plan p;
                std::string why;
                assert(k30::order(p,o,k,mode,&why));
                // Independent coverage check at the narrowest output granularity.
                std::vector<int> seen(16*32*p.num_k);
                for (const auto &q : p.c) {
                    for (size_t j=0; j<q.size(); ++j) {
                        const auto &v = q[j];
                        if (j >= 2) assert(v.s0 >= q[j-2].s0+q[j-2].len);
                        if (j) {
                            const auto &prev = q[j-1];
                            assert(v.s0 > 0 || p.slots);
                            assert(v.s0 <= prev.s0+prev.len);
                            if (v.s0 < prev.s0+prev.len) {
                                assert(v.row == prev.row || (v.col == prev.col && v.width == prev.width));
                                assert(v.k0 == (prev.k0+v.s0-prev.s0)%p.num_k);
                            }
                        }
                        for (unsigned x=v.col; x<v.col+v.width; x+=128)
                            for (unsigned s=0; s<v.len; ++s)
                                seen.at((v.row/256*32+x/128)*p.num_k+(v.k0+s)%p.num_k)++;
                    }
                }
                for (int v : seen) assert(v==1);
                ++plans;
            }
        }
    }
    printf("%d plans passed\n",plans);
}
