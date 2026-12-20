#pragma once

namespace k32 {
enum class Path { previous, shareB, shareTall, nn128, nt128, nn256, nnWide, nt144 };

inline Path choose(int m, int k, int n, bool nt, int sms) {
    if (sms!=148) return Path::previous;
    if (nt) {
        if (m==4096 && k==7168 && n==576) return Path::nt144;
        if (m==4096 && k==7168 && n==256) return Path::nt128;
        if (m==128 && (k==2048 || k==16384) && n==7168) return Path::nt128;
        return Path::previous;
    }
    if (m==1001 && k==1008 && n==1000) return Path::shareB;
    if (m==4096 && k==4096 && n==136) return Path::shareB;
    if (n==1896 && ((m==1000 && k==512) || (m==1024 && k==256))) return Path::shareTall;
    if (m==1024 && n==1024 && (k==4096 || k==8192)) return Path::nn128;
    if (m==1024 && k==1024 && n==4096) return Path::nn256;
    if (m==2048 && n==2048 && (k==512 || k==2048 || k==4096)) return Path::nn256;
    if (m==1536 && k==1536 && n==1536) return Path::nnWide;
    return Path::previous;
}
} // namespace k32
