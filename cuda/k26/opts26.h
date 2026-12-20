// The options in the name of a k26 method, such as "k26:sg1:tc128". The bench and the C interface read them here.
#pragma once
#include <cstdlib>
#include <string>
#include <vector>

#include "k26.cuh"

static std::vector<std::string> split(const std::string &s, char sep) {
    std::vector<std::string> out;
    size_t a = 0;
    while (a <= s.size()) {
        size_t b = s.find(sep, a);
        if (b == std::string::npos) b = s.size();
        if (b > a) out.push_back(s.substr(a, b - a));
        a = b + 1;
    }
    return out;
}
static bool starts(const std::string &t, const char *p) { return t.rfind(p, 0) == 0; }

struct K26Opt {
    k26::Options o;
    int st = -1, pc = -1, df = -1, rm = -1, zm = -1, su = -1, ci = -1;
    bool g2 = false;
};
// Reads the options of a k26 method. Returns false for an option that it does not know
static bool k26_options(const std::string &name, K26Opt &x) {
    k26::Options &o = x.o;
    std::vector<std::string> part = split(name, ':');
    for (size_t i = 1; i < part.size(); i++) {
        const std::string &t = part[i];
        if (t == "chain") o.chain = true;
        else if (t == "g2") x.g2 = true;
        else if (t == "nolock") o.lockstep = false;
        else if (t == "nonarrow") o.narrow = false;
        else if (t == "noov") o.overlap = false;
        else if (starts(t, "band")) o.band = atoi(t.c_str() + 4);
        else if (starts(t, "wave")) o.wave = atoi(t.c_str() + 4);
        else if (starts(t, "pieces")) o.pieces = atoi(t.c_str() + 6);
        else if (starts(t, "head")) o.head = atoi(t.c_str() + 4);
        else if (starts(t, "mcg")) o.min_cut_gain = atoi(t.c_str() + 3);
        else if (starts(t, "gap")) o.gap = atoi(t.c_str() + 3);
        else if (starts(t, "fit")) o.fit_bytes = (double)atoi(t.c_str() + 3) * 1048576.0;
        else if (starts(t, "mp")) o.min_piece = atoi(t.c_str() + 2);
        else if (starts(t, "xp")) o.max_pieces = atoi(t.c_str() + 2);
        else if (starts(t, "ru")) o.reuse = atoi(t.c_str() + 2);
        else if (starts(t, "rm")) x.rm = atoi(t.c_str() + 2);
        else if (starts(t, "tr")) o.transpose = atoi(t.c_str() + 2);
        else if (starts(t, "st")) x.st = atoi(t.c_str() + 2);
        else if (starts(t, "su")) x.su = atoi(t.c_str() + 2);
        else if (starts(t, "pc")) x.pc = atoi(t.c_str() + 2);
        else if (starts(t, "df")) x.df = atoi(t.c_str() + 2);
        else if (starts(t, "ci")) x.ci = atoi(t.c_str() + 2);
        else if (starts(t, "cl")) o.clusters = atoi(t.c_str() + 2);
        else if (starts(t, "sg")) o.single = atoi(t.c_str() + 2);
        else if (starts(t, "zf")) o.zero_first = atoi(t.c_str() + 2);
        else if (starts(t, "zm")) x.zm = atoi(t.c_str() + 2);
        else if (starts(t, "pg")) o.path_gain = atoi(t.c_str() + 2);
        else if (starts(t, "tc")) o.tile_cols = atoi(t.c_str() + 2);
        else if (starts(t, "ac")) o.add_cost = atoi(t.c_str() + 2);
        else if (starts(t, "d")) o.deal = atoi(t.c_str() + 1);
        else if (starts(t, "q")) o.quantum = atoi(t.c_str() + 1);
        else return false;
    }
    return true;
}
