#pragma once

// Plans for kernel 24: what every cluster of the launch does. Plain C++, so the plans can be made and
// checked on any machine. The kernel only reads Plan24.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#ifndef __CUDACC__
#define K24_HD inline
#else
#define K24_HD __host__ __device__ __forceinline__
#endif

#define K24_CLUSTERS 74
#define K24_MAXI 6

// bits of an item: tile 0..7, first step 8..16, steps - 1 17..22, first k 23..28, mode 29..30
// mode 0: store the sums. mode 1: store them, then raise the tile's flag. mode 2: wait for the flag, then add the sums to C
struct Plan24 {
    struct Rec {
        uint32_t n, item[K24_MAXI], pad; // 32 bytes: one sector of the L2 cache per cluster
    } c[K24_CLUSTERS];
};
struct It24 {
    int tile, row, col, s0, e, k0, mode;
};
K24_HD It24 k24_item(uint32_t w) {
    It24 r;
    r.tile = w & 255;
    r.row = (r.tile >> 4) << 8;
    r.col = (r.tile & 15) << 8;
    r.s0 = (w >> 8) & 511;
    r.e = r.s0 + ((w >> 17) & 63) + 1;
    r.k0 = (w >> 23) & 63;
    r.mode = (w >> 29) & 3;
    return r;
}
inline uint32_t k24_pack(int tile, int s0, int len, int k0, int mode) {
    return (uint32_t)tile | ((uint32_t)s0 << 8) | ((uint32_t)(len - 1) << 17) | ((uint32_t)k0 << 23) | ((uint32_t)mode << 29);
}

struct PItem {
    int tile, k0, len, mode; // k0: the first k (a whole tile that overlaps the item before takes the stream's k instead)
};
struct PlanOpt {
    bool overlap = false; // items that follow each other in the same 256 rows or the same 256 columns of C may share
                          // steps: they then use the same tiles of A, or the same tiles of B
    bool cols = true;     // with overlap: the tiles that the rows leave over are dealt column by column, so that their
                          // clusters can share steps too
    int gap = 12;         // with overlap: an item ends at least this many steps after the item before it, so that
                          // the write-out warps are done with one item when the next is ready
    int reuse = -1;       // steps between the end of item i and the start of item i + 2, which uses the same set.
                          // -1: the same as gap
    int gap_add = 24;     // the same after an adding piece
    bool q_first = true;  // with overlap: the cluster with the adding piece starts with it. Otherwise it is its second item
    bool transpose = false; // deal the tiles column by column instead of row by row
};

// Gives every item of a cluster its first step. Returns false if the list breaks a rule
inline bool k24_schedule(const std::vector<PItem> &items, const PlanOpt &o, uint32_t *out, std::string *why) {
    int n = (int)items.size();
    if (n < 1 || n > K24_MAXI) {
        if (why) *why = "item count";
        return false;
    }
    std::vector<int> s0(n), e(n), k0(n);
    for (int i = 0; i < n; i++) {
        const PItem &it = items[i];
        bool whole = it.len == 64;
        int start = 0;
        k0[i] = it.k0;
        if (i > 0) {
            bool same_band = (items[i - 1].tile >> 4) == (it.tile >> 4) || (o.cols && (items[i - 1].tile & 15) == (it.tile & 15));
            if (!o.overlap || !same_band)
                start = e[i - 1];
            else {
                // not before the item before it, and late enough that the item after it can start, once its
                // set has been read out, while this one still runs
                start = std::max(s0[i - 1], e[i - 1] + o.gap - it.len);
                if (i >= 2)
                    start = std::max(start, e[i - 2] + (items[i - 2].mode == 2 ? o.gap_add : o.reuse >= 0 ? o.reuse : o.gap));
                start = std::min(start, e[i - 1]); // no empty steps: the kernel waits for the set if it must
                if (start < e[i - 1]) {
                    // shares steps with the item before it, so both use the same k in them
                    int k_prev = (k0[i - 1] + start - s0[i - 1]) & 63;
                    if (whole)
                        k0[i] = k_prev;
                    else {
                        int d = (it.k0 - k_prev) & 63; // a piece waits for its first k to come by
                        start = start + d < e[i - 1] ? start + d : e[i - 1];
                    }
                }
            }
        }
        s0[i] = start;
        e[i] = start + it.len;
        if (s0[i] > 511) {
            if (why) *why = "too many steps";
            return false;
        }
        out[i] = k24_pack(it.tile, s0[i], it.len, k0[i], it.mode);
    }
    return true;
}

struct PlanStats {
    long steps = 0;      // stream steps of all clusters: each is one load of the tile that its items share
    long tile_steps = 0; // steps of all items: each is one load of a tile of its own per block and four products
    int max_tile_steps = 0, max_steps = 0;
};

// Checks a whole plan: every tile of C gets each of its 64 k exactly once, with one storing item and at most
// one adding item, at most two items are active per step and only items that follow each other
inline bool k24_check(const Plan24 &p, bool allow_overlap, PlanStats *st, std::string *why) {
    std::vector<int> seen(256 * 64, 0), stores(256, 0), adds(256, 0), raises(256, 0);
    PlanStats ps;
    for (int c = 0; c < K24_CLUSTERS; c++) {
        int n = p.c[c].n;
        if (n < 1 || n > K24_MAXI) { if (why) *why = "item count of cluster " + std::to_string(c); return false; }
        std::vector<It24> it(n);
        int ts = 0;
        for (int i = 0; i < n; i++) it[i] = k24_item(p.c[c].item[i]);
        if (it[0].s0 != 0) { if (why) *why = "first step"; return false; }
        for (int i = 0; i < n; i++) {
            std::string at = " (cluster " + std::to_string(c) + " item " + std::to_string(i) + ")";
            if (i > 0 && (it[i].s0 < it[i - 1].s0 || it[i].e < it[i - 1].e || it[i].s0 > it[i - 1].e)) { if (why) *why = "order or empty step" + at; return false; }
            if (i > 1 && it[i].s0 < it[i - 2].e) { if (why) *why = "set in use" + at; return false; }
            if (i > 0 && it[i].s0 < it[i - 1].e) {
                if (!allow_overlap) { if (why) *why = "overlap" + at; return false; }
                if (it[i].row != it[i - 1].row && it[i].col != it[i - 1].col) { if (why) *why = "overlap of tiles in different rows and columns" + at; return false; }
                if (((it[i - 1].k0 + it[i].s0 - it[i - 1].s0) & 63) != it[i].k0) { if (why) *why = "k differs in a shared step" + at; return false; }
            }
            for (int s = it[i].s0; s < it[i].e; s++) seen[it[i].tile * 64 + ((it[i].k0 + s - it[i].s0) & 63)]++;
            if (it[i].mode == 2) adds[it[i].tile]++; else stores[it[i].tile]++;
            if (it[i].mode == 1) raises[it[i].tile]++;
            ts += it[i].e - it[i].s0;
        }
        ps.steps += it[n - 1].e;
        ps.tile_steps += ts;
        ps.max_tile_steps = std::max(ps.max_tile_steps, ts);
        ps.max_steps = std::max(ps.max_steps, it[n - 1].e);
    }
    for (int t = 0; t < 256; t++) {
        for (int k = 0; k < 64; k++)
            if (seen[t * 64 + k] != 1) { if (why) *why = "tile " + std::to_string(t) + " k " + std::to_string(k) + " covered " + std::to_string(seen[t * 64 + k]) + " times"; return false; }
        if (stores[t] != 1 || adds[t] > 1 || raises[t] != adds[t]) { if (why) *why = "stores or flags of tile " + std::to_string(t); return false; }
    }
    if (st) *st = ps;
    return true;
}

inline int k24_tile(int t, bool transpose) { return transpose ? ((t & 15) << 4) | (t >> 4) : t; }

// Kernel 23's plan, for any lists of clusters: list g gets a share of the 256 tiles in proportion to its size,
// the first list from the top of C. Inside a list it is kernel 23: three whole tiles per cluster, and most
// clusters also do half of a tile that is cut along k. With one list of all clusters in order it is exactly
// kernel 23's plan
inline bool k24_gen_rr(Plan24 &p, const std::vector<std::vector<int>> &lists, const PlanOpt &o, std::string *why) {
    int base = 0;
    for (size_t g = 0; g < lists.size(); g++) {
        int m = (int)lists[g].size();
        int T = g + 1 == lists.size() ? 256 - base : (int)std::lround(256.0 * m / K24_CLUSTERS);
        int x = 2 * (T - 3 * m); // clusters with a piece
        if (x < 0 || x > m) { if (why) *why = "a list cannot take its share with 3 or 3.5 tiles per cluster"; return false; }
        int W = T - x / 2;
        for (int idx = 0; idx < m; idx++) {
            int c = lists[g][idx], odd = idx & 1;
            std::vector<PItem> v;
            auto tile = [&](int t) { return k24_tile(base + t, o.transpose); };
            if (idx < x) {
                int first = tile(odd * (x / 2) + idx / 2), split = tile(W + idx / 2);
                if (!odd) v = {{split, 0, 32, 1}, {first, 0, 64, 0}};
                else v = {{first, 0, 64, 0}, {split, 32, 32, 2}};
            } else
                v = {{tile(idx), 0, 64, 0}};
            v.push_back({tile(m + idx), 0, 64, 0});
            v.push_back({tile(2 * m + idx), 0, 64, 0});
            p.c[c].n = (uint32_t)v.size();
            if (!k24_schedule(v, o, p.c[c].item, why)) return false;
        }
        base += T;
    }
    return true;
}

// Plan for overlap. The tiles of a list are dealt in chunks of neighbours, so that the items of a cluster lie
// in the same 256 rows of C where possible: a pair of clusters takes 7 tiles of one row (one is cut in two
// along k, each cluster does a half and three whole tiles), and what is left of the rows goes, in order, to
// the remaining pairs and to the clusters that do three whole tiles
inline bool k24_gen_chunk(Plan24 &p, const std::vector<std::vector<int>> &lists, const PlanOpt &o, std::string *why) {
    int base = 0;
    for (size_t g = 0; g < lists.size(); g++) {
        int m = (int)lists[g].size();
        int T = g + 1 == lists.size() ? 256 - base : (int)std::lround(256.0 * m / K24_CLUSTERS);
        int x = 2 * (T - 3 * m);
        if (x < 0 || x > m) { if (why) *why = "a list cannot take its share with 3 or 3.5 tiles per cluster"; return false; }
        int pairs = x / 2, singles = m - x;
        // chunks of 7 for the pairs, taken from each row while it has 7 left, then from what is left over
        std::vector<std::vector<int>> pair_tiles, single_tiles;
        std::vector<int> left;
        int t = base, end = base + T;
        while (t < end) {
            int row_end = std::min(end, (t / 16 + 1) * 16);
            while (row_end - t >= 7 && (int)pair_tiles.size() < pairs) {
                pair_tiles.push_back({t, t + 1, t + 2, t + 3, t + 4, t + 5, t + 6});
                t += 7;
            }
            for (; t < row_end; t++) left.push_back(t);
        }
        if (o.overlap && o.cols) {
            // column by column. A column with 7 tiles left gives a pair of clusters, as a row does
            std::sort(left.begin(), left.end(), [](int a, int b) { return ((a & 15) << 4 | a >> 4) < ((b & 15) << 4 | b >> 4); });
            std::vector<int> rest;
            for (size_t i = 0; i < left.size();) {
                size_t j = i;
                while (j < left.size() && (left[j] & 15) == (left[i] & 15)) j++;
                while (j - i >= 7 && (int)pair_tiles.size() < pairs) {
                    pair_tiles.push_back(std::vector<int>(left.begin() + i, left.begin() + i + 7));
                    i += 7;
                }
                for (; i < j; i++) rest.push_back(left[i]);
            }
            left = rest;
        }
        size_t at = 0;
        while ((int)pair_tiles.size() < pairs) {
            if (at + 7 > left.size()) { if (why) *why = "left over tiles"; return false; }
            pair_tiles.push_back(std::vector<int>(left.begin() + at, left.begin() + at + 7));
            at += 7;
        }
        for (int i = 0; i < singles; i++) {
            if (at + 3 > left.size()) { if (why) *why = "left over tiles"; return false; }
            single_tiles.push_back(std::vector<int>(left.begin() + at, left.begin() + at + 3));
            at += 3;
        }
        if (at != left.size()) { if (why) *why = "tiles not all dealt"; return false; }
        auto tile = [&](int tt) { return k24_tile(tt, o.transpose); };
        // the two halves of the cut tile: the storing half starts at k = kp, the adding half at kp + 32
        int kp = (o.overlap && !o.q_first) ? (o.gap & 63) : 0;
        for (int q = 0; q < pairs; q++) {
            const std::vector<int> &w = pair_tiles[q];
            int ca = lists[g][2 * q], cb = lists[g][2 * q + 1];
            std::vector<PItem> va = {{tile(w[0]), kp, 32, 1}, {tile(w[1]), kp, 64, 0}, {tile(w[2]), 0, 64, 0}, {tile(w[3]), 0, 64, 0}};
            std::vector<PItem> vb;
            if (o.overlap && o.q_first)
                vb = {{tile(w[0]), (kp + 32) & 63, 32, 2}, {tile(w[4]), (kp + 32) & 63, 64, 0}, {tile(w[5]), 0, 64, 0}, {tile(w[6]), 0, 64, 0}};
            else
                vb = {{tile(w[4]), 0, 64, 0}, {tile(w[0]), (kp + 32) & 63, 32, 2}, {tile(w[5]), 0, 64, 0}, {tile(w[6]), 0, 64, 0}};
            p.c[ca].n = 4;
            p.c[cb].n = 4;
            if (!k24_schedule(va, o, p.c[ca].item, why) || !k24_schedule(vb, o, p.c[cb].item, why)) return false;
        }
        for (int i = 0; i < singles; i++) {
            int c = lists[g][x + i];
            std::vector<PItem> v;
            for (int tt : single_tiles[i]) v.push_back({tile(tt), 0, 64, 0});
            p.c[c].n = 3;
            if (!k24_schedule(v, o, p.c[c].item, why)) return false;
        }
        base += T;
    }
    return true;
}
