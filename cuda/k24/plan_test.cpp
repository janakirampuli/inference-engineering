// Local check of the plans of kernel 24 (no GPU): c++ -std=c++17 -O1 plan_test.cpp -o /tmp/plan_test
#include "plan24.h"
#include <cstdio>
#include <cstring>

static void show(const char *name, const Plan24 &p, bool overlap) {
    PlanStats st;
    std::string why;
    if (!k24_check(p, overlap, &st, &why)) { printf("%-28s BAD: %s\n", name, why.c_str()); return; }
    printf("%-28s ok: loads of A %ld (%.1f%% of 16384), steps of items %ld, most per cluster %d, longest stream %d\n", name, st.steps,
           100.0 * st.steps / 16384, st.tile_steps, st.max_tile_steps, st.max_steps);
}
static void dump(const Plan24 &p, int c) {
    printf("  cluster %2d:", c);
    for (unsigned i = 0; i < p.c[c].n; i++) {
        It24 it = k24_item(p.c[c].item[i]);
        printf(" [tile %3d (r%d c%d) steps %d..%d k0 %d mode %d]", it.tile, it.tile >> 4, it.tile & 15, it.s0, it.e, it.k0, it.mode);
    }
    printf("\n");
}

int main() {
    std::string why;
    std::vector<int> all;
    for (int c = 0; c < 74; c++) all.push_back(c);
    // the two groups of the B200 as the probe found them: cluster c runs on SMs 2c - 6 and 2c - 5 (mod 148)
    const char *pat = "....##....######....##....######....##....######....##....######....##....######..##....######..##....######..##....######..##....############......";
    std::vector<int> g0, g1;
    for (int c = 0; c < 74; c++) {
        int sm = (2 * c - 6 + 148) % 148;
        (pat[sm] == '.' ? g0 : g1).push_back(c);
    }
    printf("groups: %zu and %zu clusters\n", g0.size(), g1.size());

    // 1. one list: must be kernel 23's plan
    Plan24 p{};
    PlanOpt o;
    if (!k24_gen_rr(p, {all}, o, &why)) { printf("rr failed: %s\n", why.c_str()); return 1; }
    show("rr one list (kernel 23)", p, false);
    int bad = 0;
    for (int c = 0; c < 74; c++) {
        int n = c < 68 ? 4 : 3, odd = c & 1, s = 0;
        if ((int)p.c[c].n != n) bad++;
        for (int t = 0; t < n; t++) {
            bool split = c < 68 && t == odd;
            int j = t - (c < 68 && t > odd);
            int tile = j * 74 + c;
            if (j == 0 && c < 68) tile = odd * 34 + c / 2;
            if (split) tile = 222 + c / 2;
            int k0 = split && odd ? 32 : 0, k1 = split && !odd ? 32 : 64;
            It24 it = k24_item(p.c[c].item[t]);
            if (it.tile != tile || it.s0 != s || it.e != s + k1 - k0 || it.k0 != k0 || it.mode != (split ? (odd ? 2 : 1) : 0)) bad++;
            s += k1 - k0;
        }
    }
    printf("  differences from kernel 23's formula: %d\n", bad);
    dump(p, 0); dump(p, 1); dump(p, 70);

    Plan24 q{};
    if (!k24_gen_rr(q, {g0, g1}, o, &why)) { printf("rr split failed: %s\n", why.c_str()); return 1; }
    show("rr two groups, rows", q, false);
    dump(q, g0[0]); dump(q, g0[1]); dump(q, g1[0]); dump(q, g1[38]);
    o.transpose = true;
    if (!k24_gen_rr(q, {g0, g1}, o, &why)) { printf("rr split failed: %s\n", why.c_str()); return 1; }
    show("rr two groups, columns", q, false);
    o.transpose = false;

    if (!k24_gen_chunk(q, {all}, o, &why)) { printf("chunk failed: %s\n", why.c_str()); return 1; }
    show("chunk one list, no overlap", q, false);
    for (int gap : {0, 8, 12, 16, 24, 32})
        for (int qf = 0; qf < 2; qf++)
            for (int two = 0; two < 2; two++) {
                PlanOpt v;
                v.overlap = true; v.gap = gap; v.gap_add = std::min(32, 2 * gap); v.q_first = qf;
                char name[64];
                snprintf(name, sizeof name, "chunk %s gap %d %s", two ? "groups" : "one   ", gap, qf ? "qfirst" : "qsecond");
                std::vector<std::vector<int>> lists = two ? std::vector<std::vector<int>>{g0, g1} : std::vector<std::vector<int>>{all};
                if (!k24_gen_chunk(q, lists, v, &why)) { printf("%s failed: %s\n", name, why.c_str()); continue; }
                show(name, q, true);
                if (gap == 12 && two == 0) { dump(q, 0); dump(q, 1); dump(q, 4); dump(q, 5); dump(q, 64); dump(q, 65); dump(q, 70); }
            }
    // the plan in use: pairs in rows, and what the rows leave over as pairs in columns
    for (int two = 0; two < 2; two++)
        for (int cols = 0; cols < 2; cols++) {
            PlanOpt v;
            v.overlap = true; v.gap = 20; v.reuse = 0; v.gap_add = 0; v.cols = cols;
            char name[64];
            snprintf(name, sizeof name, "P %s %s", two ? "groups" : "one   ", cols ? "cols" : "rows only");
            std::vector<std::vector<int>> lists = two ? std::vector<std::vector<int>>{g0, g1} : std::vector<std::vector<int>>{all};
            if (!k24_gen_chunk(q, lists, v, &why)) { printf("%s failed: %s\n", name, why.c_str()); continue; }
            show(name, q, true);
            // every kind of cluster once
            std::vector<std::string> seen;
            for (int c = 0; c < 74; c++) {
                std::string kind;
                for (unsigned i = 0; i < q.c[c].n; i++) {
                    It24 it = k24_item(q.c[c].item[i]);
                    bool row = i > 0 && k24_item(q.c[c].item[i - 1]).row == it.row, col = i > 0 && k24_item(q.c[c].item[i - 1]).col == it.col;
                    kind += " " + std::to_string(it.s0) + ".." + std::to_string(it.e) + (it.mode == 1 ? "s" : it.mode == 2 ? "a" : "") + (row ? "R" : col ? "C" : "");
                }
                if (std::find(seen.begin(), seen.end(), kind) == seen.end()) {
                    seen.push_back(kind);
                    int n = 0;
                    for (int d = 0; d < 74; d++) {
                        std::string k2;
                        for (unsigned i = 0; i < q.c[d].n; i++) {
                            It24 it = k24_item(q.c[d].item[i]);
                            bool row = i > 0 && k24_item(q.c[d].item[i - 1]).row == it.row, col = i > 0 && k24_item(q.c[d].item[i - 1]).col == it.col;
                            k2 += " " + std::to_string(it.s0) + ".." + std::to_string(it.e) + (it.mode == 1 ? "s" : it.mode == 2 ? "a" : "") + (row ? "R" : col ? "C" : "");
                        }
                        n += k2 == kind;
                    }
                    printf("  %2d clusters, first %2d:%s\n", n, c, kind.c_str());
                    if (cols) dump(q, c);
                }
            }
        }
    return 0;
}
