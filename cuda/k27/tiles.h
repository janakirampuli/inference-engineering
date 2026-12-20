#pragma once

namespace k27 {
struct Grid {
    int rows, cols, steps, workers;

    int tiles() const { return rows * cols; }
};

#ifdef __CUDACC__
#define K27_HD __host__ __device__
#else
#define K27_HD
#endif

// When fewer than half the workers have an extra tile, give each of those
// tiles to two workers. Each worker owns one disjoint 128-column half.
struct Waves {
    int first, workers, whole, halves;
    K27_HD Waves(Grid g, int id) : first(id), workers(g.workers),
         whole(g.rows * g.cols / workers), halves(2 * (g.rows * g.cols % workers)) {}
    K27_HD int count() const { return whole + (first < halves); }
    K27_HD bool narrow(int t, bool last) const { return first < halves && t == (last ? whole : 0); }
    K27_HD int tile(int t, bool last) const {
        if (narrow(t,last)) return whole * workers + first / 2;
        return first + (t - int(!last && first < halves)) * workers;
    }
};
#undef K27_HD

inline Grid grid(int m, int k, int n, int group, int width, int sms) {
    int rows = 1 + (m - 1) / (group * 128);
    int cols = 1 + (n - 1) / width;
    int capacity = sms / group;
    return {rows, cols, 1 + (k - 1) / 64, rows * cols < capacity ? rows * cols : capacity};
}

enum class Path { original, slim32, slim64, nt144, pair128, mixed, direct };

inline Path choose(int m, int k, int n, bool nt, int sms) {
    if (sms != 148) return Path::original;
    if (!nt && k <= 1024) {
        // One wave avoids both split-K and a mostly empty second wave.
        if (k <= 512 && grid(m,k,n,1,32,sms).tiles() <= sms) return Path::slim32;
        if (grid(m,k,n,1,64,sms).tiles() <= sms) return Path::slim64;
    }
    // All subsequent paths use pairs of SMs. Leave partial row tiles to K26.
    if (m % 256) return Path::original;
    if (nt && k >= 2048 && n % 144 == 0 && n % 256 &&
        grid(m,k,n,2,144,sms).tiles() <= sms / 2 && grid(m,k,n,2,144,sms).tiles() * 4 >= sms)
        return Path::nt144;
    if (n % 256 || k > 2560) return Path::original;
    int count = grid(m,k,n,2,256,sms).tiles();
    int extra = count % (sms / 2);
    if (count < sms / 2 || extra == 0 || extra * 2 > sms / 2) return Path::original;
    // With 40-50% of a wave left, the short-K kernels can use nearly all SMs.
    if (!nt && extra * 5 >= sms) {
        if (k <= 256) return Path::pair128;
        if (k <= 768) return Path::direct;
    }
    return Path::mixed;
}
} // namespace k27
