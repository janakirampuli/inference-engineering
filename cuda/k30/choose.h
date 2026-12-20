#pragma once

namespace k30 {
// One wave of 128-row blocks. Require aligned rows on the narrower path:
// unrolling saved no time on 1001 x 1008 x 1000.
inline int width(int m, int k, int n, bool nt, int sms) {
    if (sms != 148 || nt || m <= 0 || n <= 0 || n%8 || m > 128*sms || n > 128*sms) return 0;
    int rows = (m+127)/128;
    int narrow = rows*((n+63)/64);
    if (narrow <= sms)
        return k == 1024 && m%128 == 0 && n%64 == 0 && narrow >= 32 ? 64 : 0;
    int tiles = rows*((n+127)/128);
    if (tiles < 96 || tiles > sms) return 0;
    return k == 256 || k == 384 || k == 512 || k == 1024 || k == 1536 ? 128 : 0;
}
} // namespace k30
