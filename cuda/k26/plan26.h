#pragma once

// Plans for kernel 26: what every cluster of a launch does, for any size of C = A * B.
// Plain C++, so a plan can be made and checked on any machine. The kernel only reads the packed words.
//
// C is cut into tiles of 256 x 256. A cluster of two blocks computes a tile in num_k = ceil(K / 64) steps along k.
// When C has at most one tile of 128 x 256 for each SM, or at most 128 rows, the tiles are 128 rows instead and
// every block computes tiles by itself (single). The tiles may also be 128 columns wide (see choose_shape).
// What is called a cluster below is then one block, and its items share no steps.
// The host gives every cluster a list of items. An item is a tile, or a piece of a tile along k, with the step of
// the cluster's stream at which it starts. Two items that follow each other may share steps if they lie in the same
// 256 rows of C (they then share the tile of A) or in the same columns (they share the tile of B).
//
// How the tiles are dealt when there is at least one tile for each cluster (deal 4 and 5, what deal 0 chooses):
//   1. Every cluster gets a run of f or f + 1 whole tiles of one row of tiles, where f is the number of tiles for
//      each cluster, rounded down. If at most half of the clusters would get f + 1 tiles and a tile has enough
//      k steps, two clusters share a run of 2f + 1 tiles instead: its first tile is cut in two along k, one
//      cluster stores its half and the other adds its half to C. The busiest cluster then has f + 1/2 tiles.
//   2. Every row is cut into runs in the same way, from its first tile. Clusters in different rows then work in
//      the same columns of C with the same k at the same time, so a tile of B is read by all of them within a
//      short time, and a tile of A by all clusters of its row.
//   3. The tiles that the rows leave over are dealt in the same way column by column.
// With fewer tiles than clusters a tile is cut into pieces along k, and each piece gets a cluster of its own.
// Such a tile is zeroed first: when the launch starts, the clusters of its pieces store zeros to the tile, each to
// some of its 16 parts, and every piece adds its sums to C when it is done. No piece then waits for the sums of
// another piece.
//
// When A and B together are far larger than the L2 cache, the tiles are dealt along a path in waves instead (see
// fit_bytes). Row by row, a cluster reads the 256 rows of A of its row of tiles again for every two tiles, and the
// clusters work in all rows of tiles at once, so all of A has to stay in L2 between two uses. Along the path, the
// tiles are put in one order that goes through C in bands of 8 rows of tiles, and in every wave each cluster takes
// the next 2 tiles of that order. The clusters then work in the same 8 rows and in about 19 columns of tiles at
// the same time, whatever the size of C.
// Deal 1 to 3 give other ways to deal the path, which the bench can ask for: each cluster gets a run of the path
// with the same amount of work.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace k26 {

struct Item {          // 32 bytes, as the kernel reads them
    uint32_t row, col; // first row and first column of the tile in C
    uint32_t s0, len;  // first step in the stream of the cluster, and the number of steps
    uint32_t k0;       // the k step of the first step. After the last k step the item goes on at k step 0
    uint32_t width;    // columns of the tile: 256, or 128 (a narrow tile: the last column of C, or every tile if the
                       // plan has tiles of 128 columns)
    uint32_t flag;     // bits 0 to 3: wait, bits 4 to 7: raise, bits 8 to 31: slot of the tile's flags
    uint32_t zero;     // bit 8: the tile is zeroed first. Bits 0 to 7: the write-out warps of this cluster that store
                       // zeros to their part of the tile when the launch starts
    // wait 0: the sums are stored to C. wait j: the write-out waits until the flag holds j, then adds the sums to C.
    // raise v: when the sums are in C, the flag is set to v
    uint32_t wait() const { return flag & 15; }
    uint32_t raise() const { return (flag >> 4) & 15; }
    uint32_t slot() const { return flag >> 8; }
    // A piece of a tile that is zeroed first adds its sums once the flag of its part holds 1. The warp that stored
    // the zeros of a part sets that flag
    bool zf() const { return (zero >> 8) & 1; }
    uint32_t zmask() const { return zero & 255; }
};

struct Options {
    int clusters = 0;   // pairs of SMs, or blocks if every block computes tiles by itself. 0: 74 pairs or 148 blocks (a B200)
    int deal = 0;       // 0: chosen from the sizes. Along the path: 1: only whole tiles, 2: two clusters share a cut
                        // tile, 3: every end of a run may cut a tile. Row by row, every row in the same way:
                        // 4: only whole tiles, 5: two clusters share a cut tile where that helps
    int quantum = 0;    // with deal 3: a tile is cut at a multiple of this many steps. 0: chosen
    int min_piece = 4;  // fewest steps of a piece
    int max_pieces = 8; // most pieces of a tile, when there are fewer tiles than clusters
    int pieces = 0;     // with fewer tiles than clusters: pieces of a tile. 0: chosen
    int head = -1;      // with fewer tiles than clusters: the storing piece of a tile is this many steps shorter than
                        // the adding pieces, so that its sums are in C when the adding pieces are done. -1: chosen
    int min_cut_gain = 23;  // deal 0 cuts tiles only if the busiest cluster then has this many steps less. Measured
                            // with 4 tiles for a cluster: two clusters that share a cut tile were faster with 47 and
                            // more k steps in a tile, and slower with 32 and fewer
    int transpose = -1;     // 1: columns of C take the part of rows in the order of the tiles. -1: chosen
    int band = 0;       // rows of tiles in a band of the path. 0: chosen, -1: all rows
    int wave = 0;       // whole tiles that a cluster takes in a wave of the path. 0: chosen, which is no waves
                        // unless deal is 0 and A and B are larger than fit_bytes
    bool overlap = true;  // items may share steps
    bool lockstep = true; // an item that shares no step with the one before starts at the k step (first step mod num_k),
                          // so that all clusters read the same k steps of A and B at about the same time
    bool narrow = true;   // a last column of C with at most 128 columns gets tiles of width 128
    bool chain = false;   // the pieces of a tile add one after the other. Otherwise all adding pieces wait only
                          // for the storing piece
    int tile_cols = 0;    // columns of a tile: 256, or 128. With 128 every block writes half as many sums out, and
                          // C has twice as many tiles. 0: chosen (see choose_shape)
    int single = -1;      // 1: tiles of 128 rows, one block for a tile (clusters is then the number of blocks).
                          // 0: tiles of 256 rows, a cluster of two blocks for a tile. -1: chosen (see choose_shape)
    int sms = 0;          // SMs of the device, for choose_shape and for clusters 0. 0: 148 (a B200)
    int zero_first = 1;   // 1: with fewer tiles than clusters, a tile that is cut is zeroed first and all its pieces
                          // add. 2: so is every cut tile whose pieces are the first items of their clusters. 0: never,
                          // one piece stores and the others add after it
    int add_cost = -1;    // with fewer tiles than clusters: a tile is cut only if its longest piece is this many
                          // steps shorter than the tile. -1: 12, or 3 for tiles that are zeroed first, whose pieces
                          // wait for no other piece (an add takes about a quarter longer than a store)
    int zf_pieces = 32;   // most pieces of a tile that is zeroed first, and the fewest steps of such a piece
    int zf_min_piece = 2;
    double start_cost = 0;  // steps that each further cluster of a launch costs. On a B200 all blocks of a launch start
                            // within 0.1 microseconds of each other, so the default is 0
    int path_gain = -1;   // with fewer tiles than clusters and deal 0: the tiles are dealt along the path, with the same
                          // work for every cluster, if the busiest cluster then has this many steps less than with
                          // pieces of the same length. Most clusters then get two pieces and write out twice. -1: never
    int gap = -1;         // an item ends at least this many steps after the item before it. -1: chosen
    int reuse = 0;        // steps between the end of item i and the start of item i + 2, which uses the same sums
    // A and B together above this size, with deal 0 and enough tiles for a wave: the tiles are dealt along the
    // path in waves of 2. 320 MiB is about 2.5 times the L2 cache of a B200 (126.5 MiB). Measured with
    // M = K = N: row by row was 2 to 3% faster at 6144, level at 8192, 4% slower at 9216 (324 MiB), 15% slower at
    // 10240 and 30% slower at 16384. On two sizes with 256 and 288 MiB and fewer tiles row by row was 2% faster
    double fit_bytes = 320.0 * 1048576;
    std::vector<std::vector<int>> groups; // lists of clusters. List g gets a share of C from the top, by its size
};

struct Stats {
    long tile_steps = 0;   // steps of all items
    long stream_steps = 0; // steps of all streams
    long shared_steps = 0; // steps with two items
    double copy_mb = 0;    // megabytes of A and B that the launch copies
    double store_mb = 0;   // megabytes that it stores or adds to C
    int cut_tiles = 0, pieces = 0, most_items = 0, used_clusters = 0;
    double max_work = 0, mean_work = 0; // work of a cluster in whole-tile steps (a step of a narrow tile is half)
};

struct Plan {
    int M = 0, N = 0, K = 0, tiles_m = 0, tiles_n = 0, num_k = 0, clusters = 0, slots = 0;
    int tile_rows = 256; // rows of a tile: 256, or 128 if every block computes tiles by itself
    int tile_cols = 256; // columns of a tile: 256 or 128
    int per() const { return tile_rows == 128 ? 1 : 2; } // blocks that compute a tile together
    int deal = 0, band = 0, wave = 0, quantum = 0, gap = 0;
    std::vector<std::vector<Item>> c; // the items of each cluster
    Stats st;

    // The words for the device. Every cluster has a record of stride() words: word 0 is the number of its items,
    // and its items follow from word 4, 4 words each:
    //   word 0: first step      word 1: bits 0 to 19 steps, 20 to 23 wait, 24 to 27 raise, 28 narrow, 29 zeroed first
    //           (bits 20 to 27 are then the warps that store the zeros)
    //   word 2: bits 0 to 19 first k step, 20 to 31 slot of the flags
    //   word 3: bits 0 to 15 row / tile_rows, 16 to 31 column / 128
    // The kernel copies the first 80 items of its record to shared memory when it starts, 320 words at once
    int stride() const {
        size_t most = 0;
        for (auto &v : c) most = std::max(most, v.size());
        return (int)std::max<size_t>(352, (4 + 4 * most + 31) / 32 * 32);
    }
    bool packable(std::string *why) const {
        auto fail = [&](const char *s) {
            if (why) *why = s;
            return false;
        };
        if (num_k >= (1 << 20) || slots >= (1 << 12)) return fail("too many k steps or cut tiles for the packed plan");
        if (M > 65535 * tile_rows || N > 65535 * 128) return fail("C is too large for the packed plan");
        return true;
    }
    std::vector<uint32_t> words() const {
        const size_t st = (size_t)stride();
        std::vector<uint32_t> w(st * clusters, 0);
        for (int i = 0; i < clusters; i++) {
            uint32_t *r = w.data() + st * i;
            r[0] = (uint32_t)c[i].size();
            for (size_t j = 0; j < c[i].size(); j++) {
                const Item &it = c[i][j];
                uint32_t *x = r + 4 + 4 * j;
                x[0] = it.s0;
                x[1] = it.len | (it.zf() ? it.zmask() << 20 | 1u << 29 : it.wait() << 20 | it.raise() << 24) | (it.width == 128 ? 1u << 28 : 0u);
                x[2] = it.k0 | it.slot() << 20;
                x[3] = (it.row / (uint32_t)tile_rows) | (it.col / 128) << 16;
            }
        }
        return w;
    }
};

// The path: bands of g rows of tiles. Inside a band the columns follow each other, and each column is walked
// down or up in turn, so two tiles that follow each other share their column or their row. The next band starts
// in the column where the band before it ended. g = 1 gives rows that are walked to the right and to the left in turn
inline std::vector<int> build_path(int tiles_m, int tiles_n, int g, bool transpose = false) {
    if (transpose) {
        // the same path over the columns: bands of g columns, the rows follow each other inside a band
        std::vector<int> q = build_path(tiles_n, tiles_m, g);
        for (int &t : q) t = (t % tiles_m) * tiles_n + t / tiles_m;
        return q;
    }
    std::vector<int> p;
    p.reserve((size_t)tiles_m * tiles_n);
    if (g <= 0 || g > tiles_m) g = tiles_m;
    bool right = true;
    for (int r0 = 0; r0 < tiles_m; r0 += g) {
        const int r1 = std::min(tiles_m, r0 + g);
        bool down = true;
        for (int ci = 0; ci < tiles_n; ci++) {
            const int col = right ? ci : tiles_n - 1 - ci;
            for (int ri = 0; ri < r1 - r0; ri++) p.push_back((down ? r0 + ri : r1 - 1 - ri) * tiles_n + col);
            down = !down;
        }
        right = !right;
    }
    return p;
}

namespace detail {

struct Seg {
    int tile, lo, hi; // steps lo to hi - 1 of the tile, before the k steps of its pieces are fixed
};
struct Cut {
    long i; // tile of the run
    int x;  // the cut lies before step x of that tile. 0: at its start
    bool operator==(const Cut &o) const { return i == o.i && x == o.x; }
};

} // namespace detail

// Checks a plan against the rules that the kernel relies on. It does not use the code that made the plan
inline bool check_plan(const Plan &p, std::string *why) {
    auto fail = [&](const std::string &s) {
        if (why) *why = s;
        return false;
    };
    const int S = p.num_k, Tm = p.tiles_m, Tn = p.tiles_n, TR = p.tile_rows, TC = p.tile_cols;
    if (TR != 256 && TR != 128) return fail("rows of a tile");
    if (TC != 256 && TC != 128) return fail("columns of a tile");
    if (S != (p.K + 63) / 64 || Tm != (p.M + TR - 1) / TR || Tn != (p.N + TC - 1) / TC) return fail("sizes");
    if ((int)p.c.size() != p.clusters) return fail("number of clusters");
    const size_t T = (size_t)Tm * Tn;
    std::vector<uint8_t> seen(T * S, 0);
    std::vector<int> width(T, 0);
    struct Piece {
        int cluster, pos;
        uint32_t wait, raise, slot;
        bool zf;
        uint32_t zmask;
    };
    std::vector<std::vector<Piece>> pieces(T);
    for (int c = 0; c < p.clusters; c++) {
        const auto &v = p.c[c];
        for (size_t i = 0; i < v.size(); i++) {
            const Item &it = v[i];
            const std::string at = " (cluster " + std::to_string(c) + " item " + std::to_string(i) + ")";
            if (it.row % TR || it.col % TC || (int)it.row >= p.M || (int)it.col >= p.N) return fail("tile" + at);
            if (it.width != 256 && it.width != 128) return fail("width" + at);
            if ((int)it.width > TC) return fail("a tile wider than the tiles of the plan" + at);
            if ((int)it.width < TC && (int)it.col + 128 < p.N) return fail("a narrow tile leaves columns of C out" + at);
            if (it.len < 1 || (int)it.len > S || (int)it.k0 >= S) return fail("steps" + at);
            const long s0 = it.s0, e = s0 + it.len;
            if (i == 0 && s0 != 0) return fail("first step" + at);
            if (i > 0) {
                const Item &b = v[i - 1];
                const long bs = b.s0, be = bs + b.len;
                if (s0 < bs || e < be || s0 > be) return fail("order of items, or a step without an item" + at);
                if (i > 1 && s0 < (long)v[i - 2].s0 + v[i - 2].len) return fail("sums still in use" + at);
                if (s0 < be) {
                    if (TR != 256) return fail("a shared step, with one block for a tile" + at);
                    const bool same_rows = it.row == b.row, same_cols = it.col == b.col && it.width == b.width;
                    if (!same_rows && !same_cols) return fail("shared step of tiles in other rows and columns" + at);
                    if ((b.k0 + (s0 - bs)) % S != it.k0) return fail("k differs in a shared step" + at);
                }
            }
            const size_t t = (size_t)(it.row / TR) * Tn + it.col / TC;
            if (width[t] && width[t] != (int)it.width) return fail("two widths of one tile" + at);
            if (it.zf() && (it.wait() || it.raise())) return fail("a piece of a zeroed tile with a wait or a raise" + at);
            if (!it.zf() && it.zero) return fail("zeros for a tile that is not zeroed first" + at);
            width[t] = it.width;
            for (uint32_t j = 0; j < it.len; j++) {
                uint8_t &x = seen[t * S + (it.k0 + j) % S];
                if (x) return fail("a k step is done twice" + at);
                x = 1;
            }
            pieces[t].push_back({c, (int)i, it.wait(), it.raise(), it.slot(), it.zf(), it.zmask()});
        }
    }
    for (size_t i = 0; i < T * S; i++)
        if (!seen[i]) return fail("tile " + std::to_string(i / S) + " misses k step " + std::to_string(i % S));
    // flags: one piece stores, and every value that a piece waits for is raised by exactly one other piece
    std::vector<int> slot_used(p.slots, 0);
    // waits[c][i]: the item whose write-out must be done before item i of cluster c can be written out
    std::vector<std::vector<std::pair<int, int>>> waits(p.clusters);
    for (int c = 0; c < p.clusters; c++) waits[c].assign(p.c[c].size(), {-1, -1});
    for (size_t t = 0; t < T; t++) {
        const auto &v = pieces[t];
        const std::string at = " (tile " + std::to_string(t) + ")";
        if (v.size() == 1) {
            if (v[0].wait || v[0].raise || v[0].zf) return fail("flag of a whole tile" + at);
            continue;
        }
        if (v[0].zf) {
            // zeroed first: every piece is the first item of its cluster, so the zeros are stored when the launch
            // starts, and every part of the tile gets its zeros from exactly one piece
            uint32_t all = 0;
            for (const Piece &a : v) {
                if (!a.zf || a.slot != v[0].slot || (int)a.slot >= p.slots) return fail("slot of a zeroed tile" + at);
                if (a.pos != 0) return fail("a piece of a zeroed tile is not the first item of its cluster" + at);
                if (all & a.zmask) return fail("a part of a tile is zeroed twice" + at);
                all |= a.zmask;
            }
            if (all != 255) return fail("a part of a tile is not zeroed" + at);
            if (slot_used[v[0].slot]++) return fail("slot used twice" + at);
            continue;
        }
        int stores = 0;
        for (const Piece &a : v) {
            if (a.zf) return fail("only some pieces of a tile are zeroed first" + at);
            if (a.slot != v[0].slot || (int)a.slot >= p.slots) return fail("slot" + at);
            stores += a.wait == 0;
            if (a.wait == 0 && a.raise == 0) return fail("the storing piece raises no flag" + at);
            if (a.wait && a.raise && a.raise <= a.wait) return fail("a piece raises a value that is not above the one it waits for" + at);
            for (const Piece &b : v)
                if (&a != &b && a.raise && a.raise == b.raise) return fail("a value is raised twice" + at);
            if (a.wait) {
                int found = 0;
                for (const Piece &b : v)
                    if (&a != &b && b.raise == a.wait) {
                        waits[a.cluster][a.pos] = {b.cluster, b.pos};
                        found++;
                    }
                if (found != 1) return fail("a piece waits for a value that is not raised" + at);
            }
        }
        if (stores != 1) return fail("not exactly one storing piece" + at);
        // a value that is raised after an adding piece began to wait for a lower one would be missed
        uint32_t top = 0;
        for (const Piece &a : v) top = std::max(top, a.raise);
        for (const Piece &a : v)
            if (a.wait && a.wait != top) {
                // some piece raises a higher value: it must wait for this piece, or the flag may pass by
                bool ok = false;
                for (const Piece &b : v)
                    if (b.wait == a.raise && a.raise) ok = true;
                if (!ok) return fail("a piece may miss its value" + at);
            }
        if (slot_used[v[0].slot]++) return fail("slot used twice" + at);
    }
    // no circle of waiting: item i of a cluster is written out after item i - 1, and after the piece it waits for
    std::vector<std::vector<uint8_t>> state(p.clusters);
    for (int c = 0; c < p.clusters; c++) state[c].assign(p.c[c].size(), 0);
    std::vector<std::pair<int, int>> stack;
    for (int c = 0; c < p.clusters; c++)
        for (int i = 0; i < (int)p.c[c].size(); i++) {
            if (state[c][i]) continue;
            stack.push_back({c, i});
            while (!stack.empty()) {
                const auto [a, b] = stack.back();
                if (state[a][b] == 0) {
                    state[a][b] = 1;
                    if (b > 0 && state[a][b - 1] == 0) stack.push_back({a, b - 1});
                    const auto w = waits[a][b];
                    if (w.first >= 0) {
                        if (state[w.first][w.second] == 1) return fail("the write-outs wait for each other in a circle");
                        if (state[w.first][w.second] == 0) stack.push_back(w);
                    }
                } else {
                    state[a][b] = 2;
                    stack.pop_back();
                }
            }
        }
    return true;
}

// The shape of the tiles: whether every block computes tiles by itself (tiles of 128 rows, else a cluster of two
// blocks computes tiles of 256 rows), and the columns of a tile. What the options leave open is chosen here.
//
// Left open, the tiles are the smallest of 128 x 128, 128 x 256 and 256 x 256 of which C has at most one for each
// SM. A block with one small tile copies less for a k step and writes fewer sums out, and with a tile for each SM
// no block has a second item. Measured on a B200 with 23 sizes (launches in a row, round C): the shape chosen here
// was the fastest of the four shapes or within 1% of it. Against tiles of 256 x 256 it took 20 to 33% less time on
// C of up to 64 tiles of 128 x 128, 13% less on 4096 x 576 with K = 7168, 1 to 3% less on 2048 x 2048 and
// 1024 x 4096 with K up to 1024, and 1% more on 2048 x 2048 with K = 2048. With more tiles of 128 x 256 than SMs
// (4096 x 4096 with K = 512, 2048 x 8192 with K = 256) a cluster of two blocks for a tile was 4 to 6% faster, and
// tiles of 128 columns were 25 to 40% slower there.
// With at most 128 rows of C the second block of a cluster would have no rows, so every block works alone.
struct Shape {
    bool single;
    int tile_cols;
};
inline Shape choose_shape(int M, int N, const Options &o) {
    const long sms = o.sms > 0 ? o.sms : 148;
    const long rows = (M + 127) / 128, t128 = rows * ((N + 127) / 128), t256 = rows * ((N + 255) / 256);
    Shape s;
    const bool given = o.tile_cols == 128 || o.tile_cols == 256;
    if (o.single >= 0) s.single = o.single != 0;
    else s.single = M <= 128 || (o.tile_cols == 128 ? t128 : t256) <= sms;
    s.tile_cols = given ? o.tile_cols : s.single && t128 <= sms ? 128 : 256;
    return s;
}

inline bool make_plan(int M, int N, int K, const Options &o, Plan &pl, std::string *why) {
    using detail::Cut;
    using detail::Seg;
    auto fail = [&](const std::string &s) {
        if (why) *why = s;
        return false;
    };
    pl = Plan();
    if (M < 1 || N < 1 || K < 1) return fail("sizes");
    const Shape shape = choose_shape(M, N, o);
    const bool single = shape.single;
    const int TR = single ? 128 : 256, TC = shape.tile_cols, sms = o.sms > 0 ? o.sms : 148;
    const int Tm = (M + TR - 1) / TR, Tn = (N + TC - 1) / TC, S = (K + 63) / 64;
    const int C = o.clusters > 0 ? o.clusters : single ? sms : std::max(1, sms / 2);
    const long T = (long)Tm * Tn;
    pl.M = M, pl.N = N, pl.K = K, pl.tiles_m = Tm, pl.tiles_n = Tn, pl.num_k = S, pl.clusters = C, pl.tile_rows = TR, pl.tile_cols = TC;
    pl.c.assign(C, {});
    const bool narrow_col = TC == 256 && o.narrow && N % 256 > 0 && N % 256 <= 128;
    // work of a step of a tile: 2 for a whole tile, 1 for a narrow one
    auto wstep = [&](int tile) { return TC == 128 || (narrow_col && tile % Tn == Tn - 1) ? 1 : 2; };
    const int min_piece = std::max(1, o.min_piece);
    const double ab_bytes = 2.0 * K * ((double)M + N);
    // Waves are chosen when A and B are far larger than L2, and only if the tiles are enough for a full wave
    // (not with one block for a tile: A is then at most 128 rows, and it stays in L2 whatever the order)
    const bool large = o.deal == 0 && o.wave <= 0 && ab_bytes > o.fit_bytes && T >= 4L * C && !single;
    const int band = o.band ? o.band : (large || ab_bytes > 96.0 * 1048576) ? 8 : 1;
    const int wave = o.wave > 0 ? o.wave : large ? 2 : 0;
    const int gap = o.gap >= 0 ? o.gap : std::min(20, (S + 1) / 2);
    pl.band = band, pl.wave = wave, pl.gap = gap;
    // Lists of clusters get parts of the order of the tiles. Row by row, each list then needs only its part of
    // one of A and B, and the part is of the larger one if the order goes down columns when C is wider than tall.
    // With chosen waves the bands lie along the longer side of C: the clusters of a wave then share the few rows
    // (or columns) of the band, and those belong to the smaller one of A and B
    const bool transpose = o.transpose >= 0 ? o.transpose != 0 : large ? M > N : (o.groups.size() > 1 && N > M);
    // Without waves the tiles are dealt row by row (deal 0, 4 and 5). The order is then row after row, each from
    // its first tile, and line is the number of tiles in a row. With transpose a row here is a column of C
    const bool by_rows = wave == 0 && (o.deal == 0 || o.deal >= 4);
    const long line = transpose ? Tm : Tn;
    std::vector<int> path;
    if (by_rows) {
        path.resize((size_t)T);
        for (long t = 0; t < T; t++) path[t] = transpose ? (int)((t % Tm) * Tn + t / Tm) : (int)t;
    } else path = build_path(Tm, Tn, band, transpose);

    std::vector<std::vector<int>> groups = o.groups;
    if (groups.empty()) {
        groups.push_back({});
        for (int c = 0; c < C; c++) groups[0].push_back(c);
    }
    {
        std::vector<int> count(C, 0);
        int total = 0;
        for (auto &g : groups)
            for (int c : g) {
                if (c < 0 || c >= C || count[c]++) return fail("lists of clusters");
                total++;
            }
        if (total != C) return fail("lists of clusters");
    }

    std::vector<std::vector<Seg>> segs(C);
    std::vector<double> assigned(C, 0); // work of each cluster so far
    int deal_used = 0, quantum_used = 0;
    bool few = false; // some list had fewer tiles than clusters

    // Deals the tiles P[0 .. n) to the clusters of L, which should get want[i] of the work each (the sum of want is
    // the work of these tiles). mode 1: runs end between tiles. mode 2: the clusters go in pairs, a pair gets whole
    // tiles, and the two clusters split them in the middle. mode 3: every run may end inside a tile, at a multiple
    // of q steps. Returns the runs as cuts: cluster i gets the path from cut i to cut i + 1
    auto cuts_of = [&](const int *P, long n, const std::vector<double> &want, int mode, int q) {
        const int m = (int)want.size();
        std::vector<double> cum(n + 1, 0);
        for (long i = 0; i < n; i++) cum[i + 1] = cum[i] + (double)S * wstep(P[i]);
        // the cut nearest to a place on the path, given as work from the start. q 0: between tiles
        auto snap = [&](double target, int qq) {
            long i = std::upper_bound(cum.begin(), cum.end(), target) - cum.begin() - 1;
            if (i < 0) return Cut{0, 0};
            if (i >= n) return Cut{n, 0};
            const double off = (target - cum[i]) / wstep(P[i]); // steps into tile i
            int x;
            if (qq <= 0) x = off * 2 >= S ? S : 0;
            else {
                x = (int)std::lround(off / qq) * qq;
                if (x < min_piece) x = 0;
                if (S - x < min_piece) x = S;
            }
            return x >= S ? Cut{i + 1, 0} : Cut{i, x};
        };
        std::vector<Cut> b(m + 1);
        std::vector<double> acc(m + 1, 0);
        for (int i = 0; i < m; i++) acc[i + 1] = acc[i] + want[i];
        b[0] = {0, 0};
        b[m] = {n, 0};
        auto place = [&](const Cut &c) { return cum[c.i] + (c.x ? (double)c.x * wstep(P[c.i]) : 0.0); };
        for (int i = 1; i < m; i++)
            if (mode != 2) b[i] = snap(acc[i], mode == 3 ? q : 0);
            else if (i % 2 == 0) b[i] = snap(acc[i], 0);
        if (mode == 2)
            // the two clusters of a pair split what the pair got, in the ratio of what they want
            for (int i = 1; i < m; i += 2) {
                const double lo = place(b[i - 1]), hi = place(b[i + 1]), sum = want[i - 1] + want[i];
                b[i] = snap(lo + (hi - lo) * (sum > 0 ? want[i - 1] / sum : 0.5), 1);
            }
        // a cut never lies before the cut that precedes it
        for (int i = 1; i <= m; i++)
            if (b[i].i < b[i - 1].i || (b[i].i == b[i - 1].i && b[i].x < b[i - 1].x)) b[i] = b[i - 1];
        return b;
    };
    auto work_between = [&](const int *P, const Cut &a, const Cut &b) {
        double w = 0;
        for (long i = a.i; i < b.i; i++) w += (double)S * wstep(P[i]);
        if (a.x) w -= (double)a.x * wstep(P[a.i]);
        if (b.x) w += (double)b.x * wstep(P[b.i]);
        return w;
    };

    size_t at = 0;
    double work_all = 0;
    for (int t : path) work_all += (double)S * wstep(t);
    int clusters_before = 0;
    for (size_t gi = 0; gi < groups.size(); gi++) {
        const std::vector<int> &L = groups[gi];
        const int m = (int)L.size();
        clusters_before += m;
        // this list's part of the order: its share of the tiles (row by row), or of the work (along the path)
        size_t end = path.size();
        if (gi + 1 < groups.size()) {
            if (by_rows) end = (size_t)std::llround((double)T * clusters_before / C);
            else {
                const double share = work_all * clusters_before / C;
                double w = 0;
                end = 0;
                while (end < path.size() && w + 0.5 * S * wstep(path[end]) < share) w += (double)S * wstep(path[end++]);
            }
            end = std::min(path.size(), std::max(end, at));
        }
        const int *P = path.data() + at;
        const long Tg = (long)(end - at), at0 = (long)at; // at0: the place of P[0] in the order of all tiles
        at = end;
        if (m == 0 || Tg == 0) continue;
        // full waves of whole tiles
        long pos = 0;
        if (wave > 0) {
            const long W = (long)m * wave;
            while (Tg - pos >= 2 * W) {
                for (int i = 0; i < m; i++)
                    for (int j = 0; j < wave; j++) {
                        const int t = P[pos + (long)i * wave + j];
                        segs[L[i]].push_back({t, 0, S});
                        assigned[L[i]] += (double)S * wstep(t);
                    }
                pos += W;
            }
        }
        // the rest: every cluster gets what it still lacks to the mean
        const long n = Tg - pos;
        if (n == 0) continue;
        double rest = 0, sum_assigned = 0;
        for (long i = 0; i < n; i++) rest += (double)S * wstep(P[pos + i]);
        for (int c : L) sum_assigned += assigned[c];
        int mode = o.deal, q = o.quantum;
        // Along the path with fewer tiles than clusters: every cluster gets the same work, so the runs are shorter
        // than a tile and most clusters get the end of one tile and the start of the next. No tile is cut into more
        // than 15 pieces, because the work of a cluster is at least a sixth of a narrow tile
        const long spread = std::min<long>(m, 6 * n);
        const bool few_tiles = n < m && pos == 0;
        bool along_path = few_tiles && mode == 3;
        if (few_tiles && mode != 2 && mode != 3) {
            // Fewer tiles than clusters: a tile is cut into p pieces for p clusters, or it stays whole. The storing
            // piece is shorter than the adding pieces by head steps: the adding pieces wait until its sums are in
            // C, and that takes about as long as head steps (of 0, 5, 10 and 20 steps, 20 was the fastest on the
            // three sizes that were measured). p is the count with the shortest longest piece. A tile is only cut
            // if that saves more steps than the adding costs
            // A tile that is zeroed first has no storing piece: all its pieces have the same length to within a
            // step, and there may be more than 15 of them
            const bool zeroed = o.zero_first != 0 && !o.chain;
            const int head = zeroed ? 0 : o.head >= 0 ? o.head : 20, add_cost = o.add_cost >= 0 ? o.add_cost : zeroed ? 3 : 12;
            int best_p = 1, best_len = S - add_cost, longest = S;
            // every piece has its own cluster. A tile with a storing piece has at most 15 pieces
            const long cap = zeroed ? m / n : std::min<long>(m / n, 15);
            const int forced = o.pieces > 0 ? (int)std::min<long>(o.pieces, cap) : 0;
            const int top = mode == 1 ? 1 : forced ? forced : (int)std::min<long>(zeroed ? o.zf_pieces : o.max_pieces, cap);
            if (zeroed) {
                const double start = std::max(0.0, o.start_cost);
                double best = (double)S - add_cost + start * (double)n;
                for (int p = 2; p <= top && p <= S; p++) {
                    const int len = (S + p - 1) / p;
                    if (!forced && len < std::max(1, o.zf_min_piece)) break;
                    const double cost = len + start * (double)n * p;
                    if (forced ? p == forced : cost < best) best_p = p, best = cost, longest = len;
                }
            } else
                for (int p = 2; p <= top; p++) {
                    const int ls = std::max(min_piece, (S - (p - 1) * head) / p), la = (S - ls + p - 2) / (p - 1);
                    if (ls > la || S - ls < (p - 1) * min_piece || ls >= S) continue;
                    if (forced ? p == forced : la < best_len) best_p = p, best_len = la, longest = la;
                }
            // The path is taken instead if it takes path_gain steps off the busiest cluster (rest counts a step of a
            // tile of 256 columns as 2)
            along_path = mode == 0 && !forced && o.path_gain >= 0 && !o.chain &&
                         rest / (TC == 128 ? 1.0 : 2.0) / (double)spread + o.path_gain <= (double)longest;
            if (along_path) mode = 3;
            else {
                long ci = 0;
                for (long i = 0; i < n; i++) {
                    const int t = P[i], p = best_p;
                    if (p == 1) segs[L[ci++]].push_back({t, 0, S});
                    else {
                        const int ls = zeroed ? S / p : std::max(min_piece, (S - (p - 1) * head) / p);
                        int lo = 0;
                        for (int j = 0; j < p; j++) {
                            // the storing piece first, then the rest in pieces of the same length to within a step
                            const int len = j == 0 ? ls : (S - lo) / (p - j);
                            segs[L[ci++]].push_back({t, lo, lo + len});
                            lo += len;
                        }
                    }
                }
                for (int i = 0; i < m; i++)
                    for (const Seg &sg : segs[L[i]]) assigned[L[i]] += (double)(sg.hi - sg.lo) * wstep(sg.tile);
                deal_used = best_p > 1 ? 3 : 1, quantum_used = 0;
                few = true;
                continue;
            }
        }
        if (by_rows && !along_path) {
            // Row by row: every cluster gets f tiles, and r tiles are then left. If two clusters may share a cut
            // tile and at most half of the clusters would get one of the r tiles, r pairs of clusters get 2f + 1
            // tiles each. Otherwise r clusters get f + 1 tiles
            const long f = n / m, r = n - f * m;
            const bool pairs = r > 0 && 2 * r <= m && S >= 2 * min_piece && (mode == 5 || (mode == 0 && S / 2 >= o.min_cut_gain));
            const long n_big = r, big = pairs ? 2 * f + 1 : f + 1, n_small = pairs ? m - 2 * r : m - r, small = f;
            std::vector<std::vector<long>> chunk[2]; // 0: the runs of big tiles, 1: of small. A tile is its place in P
            auto take = [&](const std::vector<long> &from, size_t &i, size_t j) {
                // runs from from[i .. j), the long ones first, while there are runs of that length to give
                while ((long)(j - i) >= big && (long)chunk[0].size() < n_big) {
                    chunk[0].push_back(std::vector<long>(from.begin() + i, from.begin() + i + big));
                    i += big;
                }
                while ((long)(j - i) >= small && (long)chunk[1].size() < n_small) {
                    chunk[1].push_back(std::vector<long>(from.begin() + i, from.begin() + i + small));
                    i += small;
                }
            };
            std::vector<long> all(n), left, rest;
            for (long i = 0; i < n; i++) all[i] = i;
            for (size_t i = 0; i < (size_t)n;) {
                // the tiles of this list in one row
                const size_t row_end = (size_t)std::min<long>(n, ((at0 + (long)i) / line + 1) * line - at0);
                take(all, i, row_end);
                for (; i < row_end; i++) left.push_back((long)i);
            }
            // what the rows leave over, column by column
            std::stable_sort(left.begin(), left.end(), [&](long a, long b) { return (at0 + a) % line < (at0 + b) % line; });
            for (size_t i = 0; i < left.size();) {
                size_t j = i;
                while (j < left.size() && (at0 + left[j]) % line == (at0 + left[i]) % line) j++;
                take(left, i, j);
                for (; i < j; i++) rest.push_back(left[i]);
            }
            // and what the columns leave over, in that order
            size_t q = 0;
            take(rest, q, rest.size());
            if (q != rest.size() || (long)chunk[0].size() != n_big || (long)chunk[1].size() != n_small) return fail("tiles left over");
            long ci = 0;
            auto whole = [&](int cluster, long place) {
                segs[cluster].push_back({P[place], 0, S});
                assigned[cluster] += (double)S * wstep(P[place]);
            };
            for (int kind = 0; kind < 2; kind++)
                for (const std::vector<long> &w : chunk[kind]) {
                    if (kind == 0 && pairs) {
                        // the first tile is cut in the middle. Each cluster starts with its half, then takes f tiles
                        const int a = L[ci++], b = L[ci++], h = S / 2;
                        segs[a].push_back({P[w[0]], 0, h});
                        segs[b].push_back({P[w[0]], h, S});
                        assigned[a] += (double)h * wstep(P[w[0]]);
                        assigned[b] += (double)(S - h) * wstep(P[w[0]]);
                        for (long i = 1; i <= f; i++) whole(a, w[i]);
                        for (long i = f + 1; i <= 2 * f; i++) whole(b, w[i]);
                    } else {
                        const int c = L[ci++];
                        for (long place : w) whole(c, place);
                    }
                }
            deal_used = std::max(deal_used, pairs ? 5 : 4), quantum_used = 0;
            continue;
        }
        const int used = (int)(along_path ? spread : std::min<long>(m, n)); // clusters that get work
        std::vector<double> want(m, 0);
        {
            const double mean = (sum_assigned + rest) / used;
            double sum = 0;
            for (int i = 0; i < used; i++) sum += want[i] = std::max(0.0, mean - assigned[L[i]]);
            for (int i = 0; i < used; i++) want[i] *= rest / sum;
        }
        std::vector<Cut> b;
        auto worst_of = [&](const std::vector<Cut> &bb) {
            double worst = 0;
            for (int i = 0; i < m; i++) worst = std::max(worst, assigned[L[i]] + work_between(P + pos, bb[i], bb[i + 1]));
            return worst;
        };
        if (mode == 0) {
            // Whole tiles, unless pairs of clusters that share a cut tile take min_cut_gain steps off the busiest
            // cluster: a cut tile is written out twice, and its second piece waits for the first
            b = cuts_of(P + pos, n, want, 1, 0);
            mode = 1;
            if (S >= 2 * min_piece && n >= m) {
                const std::vector<Cut> b2 = cuts_of(P + pos, n, want, 2, 1);
                if (worst_of(b2) + 2.0 * o.min_cut_gain <= worst_of(b)) b = b2, mode = 2;
            }
        } else {
            // with fewer tiles than clusters the runs are short, and a cut may lie at any multiple of the shortest piece
            if (mode == 3 && !q) q = along_path ? min_piece : std::max(min_piece, (S + 7) / 8);
            b = cuts_of(P + pos, n, want, mode, q);
        }
        deal_used = mode, quantum_used = mode == 3 ? q : 0;
        for (int i = 0; i < m; i++) {
            const Cut a = b[i], z = b[i + 1];
            if (a == z) continue;
            std::vector<Seg> v;
            if (a.i == z.i) v.push_back({P[pos + a.i], a.x, z.x});
            else {
                v.push_back({P[pos + a.i], a.x, S});
                for (long j = a.i + 1; j < z.i; j++) v.push_back({P[pos + j], 0, S});
                if (z.x) v.push_back({P[pos + z.i], 0, z.x});
            }
            // a run that ends with a piece and starts with a whole tile is walked backwards, so that the piece
            // comes first: its sums reach C early, and the tiles after it share steps with it
            if (z.x && !a.x && v.size() > 1) std::reverse(v.begin(), v.end());
            for (const Seg &s : v) {
                segs[L[i]].push_back(s);
                assigned[L[i]] += (double)(s.hi - s.lo) * wstep(s.tile);
            }
        }
    }
    pl.deal = deal_used, pl.quantum = quantum_used;

    // ---- the first step and the first k step of every item
    struct TileCut {
        long next = -1; // the k step at which the next piece of the tile starts. -1: no piece has its k steps yet
        struct P {
            int cluster, pos;
            long e;
        };
        std::vector<P> pieces;
    };
    std::map<int, TileCut> cut;
    // clusters in the order of the lists, which is the order of the path
    for (auto &L : groups)
        for (int c : L) {
            const std::vector<Seg> &v = segs[c];
            const int n = (int)v.size();
            std::vector<long> s0(n), e(n);
            std::vector<int> k0(n);
            for (int i = 0; i < n; i++) {
                const int len = v[i].hi - v[i].lo;
                const bool whole = len == S;
                const int row = v[i].tile / Tn, col = v[i].tile % Tn;
                TileCut *tc = whole ? nullptr : &cut[v[i].tile];
                const bool fixed = tc && tc->next >= 0; // another piece of the tile has its k steps already
                const int kfix = fixed ? (int)(tc->next % S) : 0;
                long start = 0;
                bool shares = false;
                if (i > 0) {
                    const int prow = v[i - 1].tile / Tn, pcol = v[i - 1].tile % Tn;
                    if (!o.overlap || single || (row != prow && col != pcol)) start = e[i - 1];
                    else {
                        // not before the item before it, and so that it ends gap steps after that item
                        start = std::max(s0[i - 1], e[i - 1] + gap - len);
                        if (i >= 2) start = std::max(start, e[i - 2] + o.reuse);
                        start = std::min(start, e[i - 1]); // no step without an item
                        if (start < e[i - 1] && fixed) {
                            // the piece waits until its first k step comes by in the stream
                            const int k_prev = (int)((k0[i - 1] + (start - s0[i - 1])) % S);
                            const int d = ((kfix - k_prev) % S + S) % S;
                            start = start + d < e[i - 1] ? start + d : e[i - 1];
                        }
                    }
                    shares = start < e[i - 1];
                }
                s0[i] = start;
                e[i] = start + len;
                if (shares) k0[i] = (int)((k0[i - 1] + (start - s0[i - 1])) % S);
                else if (fixed) k0[i] = kfix;
                else k0[i] = o.lockstep ? (int)(start % S) : 0;
                if (tc) {
                    tc->next = (long)k0[i] + len;
                    tc->pieces.push_back({c, i, e[i]});
                }
                Item it{};
                it.row = (uint32_t)row * TR, it.col = (uint32_t)col * TC;
                it.s0 = (uint32_t)start, it.len = (uint32_t)len, it.k0 = (uint32_t)k0[i];
                it.width = wstep(v[i].tile) == 1 ? 128 : 256;
                pl.c[c].push_back(it);
            }
        }
    // ---- the flags of the tiles that are cut: the piece that ends first stores
    int slots = 0;
    for (auto &[tile, tc] : cut) {
        (void)tile;
        auto &v = tc.pieces;
        if (v.size() < 2) continue; // cannot happen: a piece is never a whole tile
        std::sort(v.begin(), v.end(), [](const TileCut::P &a, const TileCut::P &b) {
            return a.e != b.e ? a.e < b.e : a.cluster != b.cluster ? a.cluster < b.cluster : a.pos < b.pos;
        });
        bool first_items = true;
        for (const TileCut::P &x : v) first_items = first_items && x.pos == 0;
        const bool zf = first_items && !o.chain && (o.zero_first == 2 || (o.zero_first == 1 && few));
        if (!zf && v.size() > 15) return fail("more than 15 pieces of a tile");
        for (size_t j = 0; j < v.size(); j++) {
            Item &it = pl.c[v[j].cluster][v[j].pos];
            if (zf) {
                // the 8 write-out warps of a block each have a part of the tile. Piece j stores the zeros of the
                // parts of warps j, j + p, ..., where p is the number of pieces, or 8 if there are more
                const size_t p8 = std::min<size_t>(v.size(), 8);
                uint32_t mask = 0;
                for (size_t w = 0; w < 8; w++)
                    if (j < 8 && w % p8 == j) mask |= 1u << w;
                it.flag = (uint32_t)slots << 8;
                it.zero = 256 | mask;
                continue;
            }
            uint32_t wait, raise;
            if (o.chain) wait = (uint32_t)j, raise = j + 1 < v.size() ? (uint32_t)j + 1 : 0;
            else wait = j ? 1 : 0, raise = j ? 0 : 1;
            it.flag = wait | raise << 4 | (uint32_t)slots << 8;
        }
        slots++;
        pl.st.cut_tiles++;
        pl.st.pieces += (int)v.size();
    }
    pl.slots = slots;

    // ---- what the plan costs
    Stats &st = pl.st;
    double sum_work = 0;
    for (int c = 0; c < C; c++) {
        const auto &v = pl.c[c];
        if (v.empty()) continue;
        st.used_clusters++;
        st.most_items = std::max(st.most_items, (int)v.size());
        double work = 0;
        for (size_t i = 0; i < v.size(); i++) {
            const Item &it = v[i];
            work += it.len * (it.width / 256.0);
            st.tile_steps += it.len;
            // megabytes: a tile of A is 16 KB for each block, a tile of B is 32 KB, or half for a narrow tile
            const double a_mb = TR * 128.0 / 1048576, b_mb = 32768.0 / 1048576 * it.width / 256;
            long shared = 0;
            if (i > 0) shared = std::max<long>(0, (long)v[i - 1].s0 + v[i - 1].len - it.s0);
            const bool same_rows = i > 0 && v[i - 1].row == it.row;
            st.shared_steps += shared;
            st.copy_mb += (it.len - shared) * (a_mb + b_mb) + shared * (same_rows ? b_mb : a_mb);
            const double rows = std::min<double>(TR, M - it.row), cols = std::min<double>(it.width, N - it.col);
            st.store_mb += rows * cols * 4 / 1048576;
        }
        st.stream_steps += (long)v.back().s0 + v.back().len;
        st.max_work = std::max(st.max_work, work);
        sum_work += work;
    }
    st.mean_work = st.used_clusters ? sum_work / st.used_clusters : 0;
    if (T < 1) return fail("no tiles");
    return check_plan(pl, why);
}

// one line about a plan, for logs
inline std::string describe(const Plan &p) {
    char buf[400];
    snprintf(buf, sizeof buf,
             "tiles %d x %d of %d x %d, %d k steps, deal %d quantum %d band %d wave %d gap %d: %d of %d clusters, busiest %.1f steps "
             "(mean %.1f), %d cut tiles in %d pieces, %.0f%% of the steps shared, copies %.0f MB, stores %.0f MB, most items %d",
             p.tiles_m, p.tiles_n, p.tile_rows, p.tile_cols, p.num_k, p.deal, p.quantum, p.band, p.wave, p.gap, p.st.used_clusters, p.clusters, p.st.max_work,
             p.st.mean_work, p.st.cut_tiles, p.st.pieces, p.st.tile_steps ? 200.0 * p.st.shared_steps / p.st.tile_steps : 0.0,
             p.st.copy_mb, p.st.store_mb, p.st.most_items);
    return buf;
}

} // namespace k26
