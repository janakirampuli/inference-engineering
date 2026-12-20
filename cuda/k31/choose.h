#pragma once

namespace k31 {
enum class Path { previous, tiny8, warp, pair32, pair128, pair256 };

inline Path choose(int m, int k, int n, bool nt, int sms) {
    if (sms!=148) return Path::previous;
    if (nt) return m==128 && k==2048 && n==7168 ? Path::pair128 : Path::previous;
    if (m==4096 && k==4096 && n==136) return Path::pair128;
    if (m<=0 || m>2048 || n<=0 || n>2048 || n%8) return Path::previous;
    if (m==8 && k==8 && n==8) return Path::tiny8;
    if ((k==128 || k==256) && m<=256 && n<=256 && m%32==0 && n%16==0) return Path::warp;
    if (k==200 && (m+63)/64*((n+31)/32)<=148) return Path::warp;

    // Each pair of SMs computes one tile. Avoid starting another wave.
    int rows=(m+127)/128;
    int narrow=rows*((n+31)/32);
    if ((k==512 || k==1024) && narrow>=56 && narrow<=74 && m%128==0 && n%32==0)
        return Path::pair32;
    int tiles=rows*((n+127)/128);
    if (tiles>=56 && tiles<=74 && (k==512 || k==1008 || k==1024)) return Path::pair128;
    if (m==1024 && n==1024 && k==4096) return Path::pair128;
    if (tiles>74 && k==512 && rows*((n+255)/256)<=74) return Path::pair256;
    return Path::previous;
}
} // namespace k31
