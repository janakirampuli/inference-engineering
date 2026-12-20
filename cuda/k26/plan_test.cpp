// CPU test of the plans of kernel 26. It makes plans for many sizes of C, checks each with check_plan (which does not
// share code with make_plan), and replays what the copy thread and the product thread of the kernel do with the ring
// of shared memory, to see that no step is loaded over tiles that the tensor cores may still read.
//
//   c++ -std=c++17 -O2 cuda/k26/plan_test.cpp -o /tmp/plan_test && /tmp/plan_test
//   /tmp/plan_test M K N [clusters [deal [lists [band [wave [single [zero_first [max_pieces [path_gain [tile_cols]]]]]]]]]]   prints
#include <cstdio>
#include <cstdlib>
#include <random>

#include "plan26.h"

using namespace k26;

// the ring of the kernel: K26_UNITS units, K26_NB pairs of barriers
static const int NU = 12, NB = 6;

// Replays the stream of one cluster. Returns false if a step would be loaded over a step that is not yet used up,
// or if the product thread would look for a step in another place than the copy thread put it
static bool ring_ok(const std::vector<Item> &v, std::string *why) {
    if (v.empty()) return true;
    // sizes of the steps: 2 units for one item, 3 for two
    std::vector<int> size;
    for (size_t i = 0; i < v.size(); i++) {
        const long s0n = i + 1 < v.size() ? v[i + 1].s0 : (1L << 40), e = (long)v[i].s0 + v[i].len;
        while ((long)size.size() < std::min(e, s0n)) size.push_back(2);
        while ((long)size.size() < e) size.push_back(3);
    }
    const int A1 = std::min(NU / 2, NB), A2 = NU / 3;
    // the copy thread
    std::vector<int> at(size.size()), ahead(size.size());
    {
        int u = 0, size_now = 0;
        long change = -(1 << 20), before = -(1 << 20);
        for (long s = 0; s < (long)size.size(); s++) {
            const int z = size[s];
            if (z != size_now) {
                if (size_now) before = change, change = s;
                size_now = z;
                if (z == 2) u += u & 1;
                else u += u % 3 ? 3 - u % 3 : 0;
                if (u >= NU) u -= NU;
            }
            const int A = z == 2 ? A1 : A2;
            const int ah = change - before >= NB ? (z == 2 ? std::min(A2, A1) : std::max(A2 - 1, 1)) : 1;
            ahead[s] = s < change + A ? ah : A;
            at[s] = u;
            u += z;
            if (u == NU) u = 0;
            if (u > NU) { *why = "a step wraps around the ring"; return false; }
        }
    }
    // steps s - ahead + 1 to s - 1 may still be in use when step s is loaded
    for (long s = 0; s < (long)size.size(); s++) {
        if (ahead[s] > NB) { *why = "more steps ahead than barriers"; return false; }
        for (long r = std::max(0L, s - ahead[s] + 1); r < s; r++)
            if (at[r] < at[s] + size[s] && at[s] < at[r] + size[r]) {
                *why = "step " + std::to_string(s) + " is loaded over step " + std::to_string(r);
                return false;
            }
    }
    // the product thread finds every step by itself
    {
        int o = 0;
        long s = 0;
        for (size_t i = 0; i < v.size(); i++) {
            const long s0n = i + 1 < v.size() ? v[i + 1].s0 : (1L << 40), e = (long)v[i].s0 + v[i].len, end1 = std::min(e, s0n);
            if (s < end1) {
                if (o & 1) o = o + 1 == NU ? 0 : o + 1;
                for (; s < end1; s++) {
                    if (o != at[s]) { *why = "the product thread and the copy thread disagree at step " + std::to_string(s); return false; }
                    o += 2;
                    if (o == NU) o = 0;
                }
            }
            if (s < e) {
                if (o % 3) {
                    o += 3 - o % 3;
                    if (o == NU) o = 0;
                }
                for (; s < e; s++) {
                    if (o != at[s]) { *why = "the product thread and the copy thread disagree at step " + std::to_string(s); return false; }
                    o += 3;
                    if (o == NU) o = 0;
                }
            }
        }
    }
    return true;
}

// Reads the words of the plan as the kernel does (item_of in k26.cuh) and compares them with the items
static bool words_ok(const Plan &p, std::string *why) {
    if (!p.packable(why)) return false;
    const std::vector<uint32_t> w = p.words();
    const size_t st = (size_t)p.stride();
    if (st < 4 + 320 || w.size() != st * p.clusters) { *why = "size of the records"; return false; }
    for (int c = 0; c < p.clusters; c++) {
        const uint32_t *r = w.data() + st * c;
        if (r[0] != p.c[c].size() || 4 + 4 * p.c[c].size() > st) { *why = "number of items in a record"; return false; }
        for (size_t i = 0; i < p.c[c].size(); i++) {
            const Item &it = p.c[c][i];
            const uint32_t *x = r + 4 + 4 * i, a = x[1], b = x[2], d = x[3];
            const bool zf = (a >> 29) & 1;
            const bool flags = zf ? it.zf() && ((a >> 20) & 255) == it.zmask() && !it.wait() && !it.raise()
                                  : !it.zf() && ((a >> 20) & 15) == it.wait() && ((a >> 24) & 15) == it.raise();
            const bool same = x[0] == it.s0 && (a & 0xFFFFF) == it.len && flags && (((a >> 28) & 1) ? 128u : 256u) == it.width &&
                              (b & 0xFFFFF) == it.k0 && (b >> 20) == it.slot() && (d & 0xFFFF) * (uint32_t)p.tile_rows == it.row &&
                              ((d >> 16) << 7) == it.col;
            if (!same) { *why = "an item reads back differently"; return false; }
        }
    }
    return true;
}

static long made = 0, failed = 0;

static bool try_plan(int M, int K, int N, const Options &o, bool print, const char *tag) {
    Plan p;
    std::string why;
    made++;
    bool ok = make_plan(M, N, K, o, p, &why);
    // with one block for a tile every step takes three units and no items share steps (check_plan), so the ring of
    // four steps needs no replay
    if (ok && p.tile_rows == 256)
        for (int c = 0; c < p.clusters && ok; c++) ok = ring_ok(p.c[c], &why);
    if (ok) ok = words_ok(p, &why);
    if (!ok) {
        failed++;
        printf("FAILED %s M %d K %d N %d clusters %d deal %d band %d wave %d chain %d single %d zero first %d tile cols %d: %s\n", tag, M, K, N,
               o.clusters, o.deal, o.band, o.wave, (int)o.chain, o.single, o.zero_first, o.tile_cols, why.c_str());
        return false;
    }
    if (print) printf("%-8s %6d %6d %6d  %s\n", tag, M, K, N, describe(p).c_str());
    return true;
}

int main(int argc, char **argv) {
    if (argc >= 4) {
        Options o;
        if (argc > 4) o.clusters = atoi(argv[4]);
        if (argc > 5) o.deal = atoi(argv[5]);
        if (argc > 6 && atoi(argv[6]) > 1) {
            // lists of clusters, as a device with that many halves of L2 would give them
            o.groups.resize(atoi(argv[6]));
            for (int c = 0; c < o.clusters; c++) o.groups[c * (int)o.groups.size() / o.clusters].push_back(c);
        }
        if (argc > 7) o.band = atoi(argv[7]);
        if (argc > 8) o.wave = atoi(argv[8]);
        if (argc > 9) o.single = atoi(argv[9]);
        if (argc > 10) o.zero_first = atoi(argv[10]);
        if (argc > 11) o.max_pieces = atoi(argv[11]);
        if (argc > 12) o.path_gain = atoi(argv[12]);
        if (argc > 13) o.tile_cols = atoi(argv[13]);
        Plan p;
        std::string why;
        if (!make_plan(atoi(argv[1]), atoi(argv[3]), atoi(argv[2]), o, p, &why)) {
            printf("failed: %s\n", why.c_str());
            return 1;
        }
        printf("%s\n", describe(p).c_str());
        for (int c = 0; c < p.clusters; c++) {
            printf("cluster %2d:", c);
            for (const Item &it : p.c[c])
                if (it.zf()) printf(" [%u,%u w%u s%u+%u k%u z%02x]", it.row / p.tile_rows, it.col / p.tile_cols, it.width, it.s0, it.len, it.k0, it.zmask());
                else printf(" [%u,%u w%u s%u+%u k%u f%u/%u]", it.row / p.tile_rows, it.col / p.tile_cols, it.width, it.s0, it.len, it.k0, it.wait(), it.raise());
            printf("\n");
        }
        return 0;
    }
    // the sizes of the sweep, as M K N
    const int sweep[][3] = {
        {1024, 256, 1896},  {1000, 512, 1896},  {4096, 512, 4096},   {4096, 1024, 4096},  {4096, 2048, 4096},  {2048, 1024, 8192},
        {5000, 3000, 6000}, {4096, 64, 4096},   {4096, 128, 4096},   {4096, 256, 4096},   {4096, 768, 4096},   {4096, 1536, 4096},
        {4096, 3072, 4096}, {4096, 4096, 4096}, {4096, 8192, 4096},  {1024, 1024, 1024},  {2048, 2048, 2048},  {3072, 3072, 3072},
        {6144, 6144, 6144}, {8192, 8192, 8192}, {1024, 4096, 1024},  {2048, 4096, 2048},  {1024, 8192, 1024},  {2048, 512, 2048},
        {8192, 1024, 2048}, {8192, 2048, 4096}, {4096, 2048, 8192},  {16384, 512, 1024},  {1024, 512, 16384},  {4000, 4096, 4104},
        {1001, 1008, 1000}, {8192, 1024, 8192}, {16384, 1024, 16384},
        // the sizes that DeepGEMM tests, with M = 4096 and M = 128
        {4096, 7168, 2112}, {4096, 7168, 576},  {4096, 1536, 24576}, {4096, 512, 32768},  {4096, 16384, 7168}, {4096, 7168, 4096},
        {4096, 2048, 7168}, {4096, 7168, 256},  {4096, 7168, 129280}, {128, 7168, 2112},  {128, 7168, 4096},   {128, 7168, 129280},
        {128, 7168, 576},   {128, 1536, 24576}, {128, 512, 32768},   {128, 16384, 7168},  {128, 2048, 7168},   {100, 512, 100},
        // edges
        {1, 8, 8},          {8, 8, 8},          {256, 64, 256},      {257, 72, 264},      {300, 200, 520},     {129, 64, 129 * 8},
        {511, 1000, 392},   {4096, 4096, 136},  {64, 4096, 4096},    {12288, 4096, 12288}, {32768, 256, 32768},
        // A and B far larger than L2
        {9216, 9216, 9216}, {12288, 12288, 12288}, {16384, 16384, 16384}, {4096, 32768, 4096}, {16384, 16384, 2048}, {1024, 7168, 129280},
    };
    for (auto &s : sweep) {
        // as gemm_init does: one worker for each SM if every block computes tiles by itself
        // clusters 0, as gemm_init sets it on a B200: 74 clusters, or one worker for each of the 148 SMs if every block
        // computes tiles by itself
        Options def;
        try_plan(s[0], s[1], s[2], def, true, "default");
    }
    // every option on the sizes of the sweep
    for (auto &s : sweep)
        for (int clusters : {1, 2, 3, 37, 66, 74, 75})
            for (int deal : {0, 1, 2, 3, 4, 5})
                for (int band : {0, 1, 8, -1})
                    for (int wave : {-1, 0, 1, 2, 3})
                        for (int chain : {0, 1}) {
                            Options o;
                            o.clusters = clusters, o.deal = deal, o.band = band, o.wave = wave, o.chain = chain;
                            o.single = (clusters + deal + band + wave + 8) % 3 - 1, o.zero_first = (clusters + deal + wave + chain + 8) % 3;
                            o.tile_cols = 128 * ((clusters + band + chain + 8) % 3); // chosen, 128 or 256
                            if (clusters == 74 && wave <= 0) {
                                o.groups.resize(2);
                                for (int c = 0; c < 74; c++) o.groups[(c * 7 % 74) < 37].push_back(c);
                            }
                            try_plan(s[0], s[1], s[2], o, false, "options");
                        }
    // random sizes
    std::mt19937 rng(25);
    for (int i = 0; i < 20000; i++) {
        auto dim = [&](int top) {
            const int kind = rng() % 4;
            int v = kind == 0 ? 1 + rng() % 600 : kind == 1 ? 256 * (1 + rng() % 24) : kind == 2 ? 1 + rng() % top : 8 * (1 + rng() % 300);
            return v;
        };
        const int M = dim(9000), N = dim(9000), K = 8 * (1 + rng() % (rng() % 3 ? 160 : 1100));
        Options o;
        const int cl[] = {1, 2, 5, 16, 37, 66, 74, 80, 148, 0};
        o.clusters = cl[rng() % 10];
        o.path_gain = (int)(rng() % 32) - 1;
        o.tile_cols = 128 * (int)(rng() % 3); // chosen, 128 or 256
        if (rng() % 4 == 0) o.sms = 1 + rng() % 300;
        o.single = (int)(rng() % 3) - 1, o.zero_first = rng() % 3, o.add_cost = (int)(rng() % 21) - 1;
        o.zf_pieces = 1 + rng() % 80, o.zf_min_piece = rng() % 6;
        if (rng() % 3 == 0) o.start_cost = (double)(rng() % 100) / 200.0;
        o.deal = rng() % 6, o.band = (int)(rng() % 4) - 1, o.wave = (int)(rng() % 5) - 1, o.chain = rng() % 2;
        o.overlap = rng() % 8 != 0, o.lockstep = rng() % 4 != 0, o.narrow = rng() % 4 != 0;
        o.min_piece = 1 + rng() % 6, o.max_pieces = 1 + rng() % 12, o.reuse = rng() % 3;
        if (rng() % 3 == 0) o.gap = rng() % 30;
        if (rng() % 3 == 0) o.pieces = rng() % 17;
        o.head = (int)(rng() % 26) - 1, o.min_cut_gain = rng() % 40, o.transpose = (int)(rng() % 3) - 1;
        if (rng() % 3 == 0) o.fit_bytes = 0; // waves are chosen for every size with enough tiles
        if (rng() % 3 == 0) {
            // two or three lists of clusters, in any order
            o.groups.resize(2 + rng() % 2);
            const int sms = o.sms > 0 ? o.sms : 148;
            const int count = o.clusters > 0 ? o.clusters : choose_shape(M, N, o).single ? sms : std::max(1, sms / 2);
            for (int c = 0; c < count; c++) o.groups[rng() % o.groups.size()].push_back(c);
        }
        try_plan(M, K, N, o, false, "random");
    }
    printf("%ld plans made, %ld failed\n", made, failed);
    return failed != 0;
}
