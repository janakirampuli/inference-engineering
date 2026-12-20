#include "placement.h"
#include <cassert>
#include <set>

// Count distinct operand panels in windows of eight adjacent queues. The
// hardware may assign these queues to different GPCs and start them at skew.
static int panels(const k26::Plan &p, const std::vector<std::vector<int>> &groups) {
    std::set<std::tuple<int,int,int,int>> requests;
    int count = 0;
    for (auto &list : groups) {
        requests.clear();
        for (size_t j = 0; j < list.size(); ++j) {
            for (const auto &q : p.c[list[j]]) {
                for (unsigned t = 0; t < q.len; ++t) {
                    int k = (q.k0 + t) % p.num_k;
                    requests.emplace(j/8,q.s0+t,k,q.row);
                    requests.emplace(j/8,q.s0+t,k,-1-int(q.col));
                }
            }
        }
        count += int(requests.size());
    }
    return count;
}

int main() {
    std::string why;
    // Hybrid Stream-K on the 108 tiles left after two data-parallel waves.
    int worst = 0, cuts = 0;
    for (int i=0; i<74; ++i) {
        int first = i*108*64/74, end = (i+1)*108*64/74;
        worst = std::max(worst,128+end-first);
        if (first%64) ++cuts;
    }
    assert(worst == 222 && cuts == 72);
    printf("Hybrid Stream-K 4096 cubed: %d steps, %d extra pieces\n",worst,cuts);
    for (int left : {36,37,38}) {
        k26::Options o;
        o.sms = 148;
        o.groups.resize(2);
        for (int i=0; i<74; ++i) o.groups[i>=left].push_back(i);
        for (int k : {3072,4096,6144,7168}) {
            k26::Plan base;
            assert(k26::make_plan(4096,4096,k,o,base,&why));
            if (k == 4096 && left == 37) {
                assert(base.st.max_work == 224 && base.st.cut_tiles == 34 && base.st.pieces == 68);
            }
            printf("%d+%d K=%d original %d", left,74-left,k,panels(base,o.groups));
            for (int stride : {1,4,8}) for (bool by_b : {false,true}) {
                k26::Plan p = base;
                assert(k28::place(p,o.groups,by_b,stride,&why));
                printf(" %c%d %d",by_b?'B':'A',stride,panels(p,o.groups));
            }
            puts("");
        }
    }
}
