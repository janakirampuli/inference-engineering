#include "tiles.h"
#include "columns.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>

int main() {
    using k27::Path;
    using k27::choose;
    assert(choose(4096,4096,4096,false,148) == Path::original);
    assert(choose(4096,512,4096,false,148) == Path::direct);
    assert(choose(4096,1536,4096,false,148) == Path::mixed);
    assert(choose(128,1536,24576,false,148) == Path::original);
    assert(choose(4096,256,4096,false,148) == Path::pair128);
    assert(choose(4096,7168,576,true,148) == Path::nt144);
    assert(choose(1024,1024,1024,false,148) == Path::slim64);
    assert(choose(512,512,512,false,148) == Path::slim32);
    assert(choose(512,512,512,false,132) == Path::original);
    assert(choose(4096,4096,4100,true,148) == Path::original);
    std::mt19937 rng(20261216);
    for (int test = 0; test < 10000; ++test) {
        int m = 1 + rng() % 4500, n = 4 * (1 + rng() % 1250), k = 8 * (1 + rng() % 384);
        int group = 1 + rng() % 2, sm = 100 + rng() % 80;
        int w = 16 * (2 + rng() % (8 * group - 1));
        auto g = k27::grid(m, k, n, group, w, sm);
        for (bool last : {false,true}) {
            if (k27::Waves(g,0).halves > g.workers) continue;
            std::vector<int> seen(2 * g.tiles());
            for (int id = 0; id < g.workers; ++id) {
                k27::Waves p(g,id);
                for (int t = 0; t < p.count(); ++t) {
                    bool narrow = p.narrow(t,last);
                    int tile = p.tile(t,last);
                    assert(tile >= 0 && tile < g.tiles());
                    for (int j = 0; j < 2; ++j)
                        if (!narrow || j == (id & 1)) assert(!seen[2 * tile + j]++);
                }
            }
            assert(std::count(seen.begin(),seen.end(),1) == 2 * g.tiles());
        }
        assert(g.workers * group <= sm && g.steps * 64 >= k && (g.steps - 1) * 64 < k);
        std::vector<int> seen(g.tiles());
        long area = 0;
        for (int first = 0; first < g.workers; ++first) {
            int count = 1 + (g.tiles() - 1 - first) / g.workers;
            if (first == 0) {
                int issued = 0;
                for (int warp = 0; warp < 6; ++warp) {
                    int next = warp, phase = 0;
                    for (int t = 0; t < count; ++t) {
                        int s = next;
                        for (; s < g.steps; s += 6) {
                            int index = t * g.steps + s;
                            assert(index % 6 == warp && ((index / 6) & 1) == phase);
                            phase ^= 1;
                            ++issued;
                        }
                        next = s - g.steps;
                    }
                }
                assert(issued == count * g.steps);
            }
            int slot = 0, phase = 0, release[6] = {};
            for (int t = 0; t < count; ++t) {
                int tile = first + t * g.workers;
                assert(tile < g.tiles() && !seen[tile]++);
                int col = tile % g.cols * w, row = tile / g.cols * 128 * group;
                for (int r = 0; r < group; ++r) {
                    int rows = std::max(0, std::min(128, m - row - 128 * r));
                    for (int x = 0; x < w; x += 32)
                        area += rows * std::max(0, std::min({32, n - col - x, w - x}));
                }
                for (int s = 0; s < g.steps; ++s) {
                    int index = t * g.steps + s;
                    if (index >= 6) assert(release[slot] == (phase ^ 1));
                    assert(index % 6 == slot && ((index / 6) & 1) == phase);
                    release[slot] = phase;
                    if (++slot == 6) slot = 0, phase ^= 1;
                }
            }
        }
        assert(area == (long)m * n);
        long direct = 0;
        for (int by = 0; by < g.rows; ++by)
            for (int bx = 0; bx < g.cols * group; ++bx) {
                int row = (by * group + bx % group) * 128, col = (bx / group) * w;
                direct += std::max(0, std::min(128, m - row)) * std::min(w, n - col);
            }
        assert(direct == area);
    }
    puts("10000 grids passed");
    int plans = 0;
    for (int test = 0; test < 3000; ++test) {
        int m = 1 + rng() % 8192, n = (1 + rng() % 42) * 256, k = (1 + rng() % 768) * 8;
        k26::Options opt;
        opt.groups.resize(2);
        int split = 31 + rng() % 12;
        for (int i = 0; i < 74; ++i) opt.groups[i < split].push_back(i * 7 % 74);
        for (int transpose : {0,1}) for (bool last : {true,false}) {
            opt.transpose = transpose;
            k26::Plan p;
            std::string why;
            if (!k27::columns(m,k,n,opt,p,last,rng()%40,&why)) continue;
            int cells = (m + 255) / 256 * (n / 128);
            std::vector<int> coverage(cells);
            for (auto &items : p.c) {
                assert(items[0].s0 == 0);
                for (size_t i = 0; i < items.size(); ++i) {
                    auto &v = items[i];
                    assert(!v.flag && !v.zero && v.len == (k+63)/64 && v.k0 == v.s0 % v.len);
                    assert(v.col % 128 == 0 && v.row % 256 == 0 && v.col + v.width <= n && v.row < m);
                    for (int x = v.col; x < v.col + v.width; x += 128)
                        assert(!coverage[v.row/256 * (n/128) + x/128]++);
                    if (i >= 2) assert(v.s0 >= items[i-2].s0 + v.len);
                    if (!i) continue;
                    auto &prev = items[i-1];
                    assert(prev.s0 <= v.s0 && v.s0 <= prev.s0 + v.len);
                    if (v.s0 < prev.s0 + v.len)
                        assert(prev.row == v.row || (prev.col == v.col && prev.width == v.width));
                }
            }
            assert(std::count(coverage.begin(), coverage.end(), 1) == cells);
            ++plans;
        }
    }
    assert(plans > 1000);
    printf("%d mixed-width plans passed\n",plans);
}
