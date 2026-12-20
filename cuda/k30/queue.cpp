#include "queue.h"
#include "../k27/columns.h"
#include <cassert>
#include <cstdio>
#include <numeric>
#include <random>

int main() {
    k26::Options o;
    o.sms = 148;
    std::vector<int> ids(74);
    std::iota(ids.begin(),ids.end(),0);
    std::mt19937 rng(74);
    k30::Queues q{};
    std::string why;
    int checked = 0;
    for (int trial=0; trial<8; ++trial) {
        std::shuffle(ids.begin(),ids.end(),rng);
        o.groups = {{ids.begin(),ids.begin()+37},{ids.begin()+37,ids.end()}};
        for (int m : {2560,3072,4096,5120}) {
            for (int k : {1024,1280,1536,1792,2048,2560,3072,4096,6144,7168,8192}) {
                k26::Plan p;
                if (k<=2560 && m!=3072)
                    assert(k27::columns(m,k,m,o,p,false,k/128,&why));
                else assert(k26::make_plan(m,m,k,o,p,&why));
                if (m == 5120) {
                    assert(!k30::pack(p,q));
                    continue;
                }
                assert(k30::pack(p,q));
                auto words = p.words();
                for (int i=0; i<74; ++i) {
                    auto *record = words.data()+i*p.stride();
                    unsigned n = (q.w[i][1]&0xfffff) ? 1+(q.w[i][1]>>30) : 0;
                    assert(n==record[0]);
                    for (unsigned j=0; j<4*n; ++j)
                        assert((q.w[i][j] & (j==1 ? 0x3fffffffu : ~0u)) == record[j+4]);
                }
                ++checked;
            }
        }
    }
    printf("%d plans round-tripped, oversized queues rejected\n",checked);
}
