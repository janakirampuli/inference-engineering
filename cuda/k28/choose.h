#pragma once

namespace k28 {
enum class Path { previous, nn16, nn32, nt192, nt224 };

// One output tile per SM. Keep K27's paired and overlapping tiles for larger grids.
inline Path choose(int m, int k, int n, bool nt, int sms) {
    if (sms != 148 || m < 1 || k < 128 || n < 1 || k % 8 || n % 16) return Path::previous;
    int rows = 1 + (m-1)/128;
    int capacity = sms / rows;
    if (!nt && k <= 512) {
        if (n <= 16*capacity) return Path::nn16;
        if (k >= 256 && n <= 32*capacity) return Path::nn32;
    }
    if (nt && m % 128 == 0 && m <= 256 && k % 64 == 0 && k >= 512 && k <= 2048 &&
        n > 128*capacity) {
        if (n <= 192*capacity) return Path::nt192;
        if (n <= 224*capacity) return Path::nt224;
    }
    return Path::previous;
}
} // namespace k28
