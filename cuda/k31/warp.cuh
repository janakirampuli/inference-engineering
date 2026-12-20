#pragma once
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace k31 {
using BF = __nv_bfloat16;

static __global__ void tiny(const BF *a, const BF *b, float *c) {
    int lane = threadIdx.x;
    uint32_t av = reinterpret_cast<const uint32_t *>(a)[lane];
    uint32_t pair = reinterpret_cast<const uint32_t *>(b)[lane];
    // Transpose an 8x8 matrix in one warp. Each lane needs two adjacent
    // rows of the same column from B for the lower half of the K fragment.
    int src = 8*(lane%4)+lane/8;
    int shift = 16*((lane/4)%2);
    uint32_t lo = __shfl_sync(0xffffffff,pair,src) >> shift;
    uint32_t hi = __shfl_sync(0xffffffff,pair,src+4) >> shift;
    uint32_t bv = (lo&65535) | (hi<<16);
    float x,y;
    asm volatile("{ .reg .f32 p,q; mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,p,q}, {%2,%4,%4,%4}, {%3,%4}, {%5,%5,%5,%5}; }"
                 : "=f"(x),"=f"(y) : "r"(av),"r"(bv),"r"(0),"f"(0.f));
    reinterpret_cast<float2 *>(c)[lane] = make_float2(x,y);
}

// Each row holds Width/8 vectors. The same XOR sends the eight rows of
// ldmatrix to eight distinct groups of shared memory banks.
template<int Width>
__device__ __forceinline__ int word(int row, int vec) {
    return row*(Width/8) + (vec ^ ((row/(64/Width)) & (Width/8-1)));
}

template<bool Full>
__device__ __forceinline__ void copy(uint32_t dst, const BF *src, int offset, bool valid) {
    if constexpr (Full) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"(dst), "l"(src+offset) : "memory");
    } else {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(dst), "l"(src+(valid ? offset : 0)), "r"(valid ? 16 : 0) : "memory");
    }
}

// One warp accumulates 16 x 16 in registers. All input slices are in flight
// before the first MMA, with no reused buffer or tensor memory allocation.
template<int M, int N, int K>
__global__ void warp_tile(const BF *__restrict__ a, const BF *__restrict__ b, float *__restrict__ c,
                          int m, int n) {
    constexpr bool Full = K%64==0;
    constexpr int threads = (M/16)*(N/16)*32, Steps = (K+63)/64;
    constexpr int bytes = (M+N)*128;
    static_assert(Steps<=4 && (M*8)%threads==0 && (N*8)%threads==0 && (M+N)*8<=16*threads);
    static_assert(Full || (K==200 && threads>=2*M && threads>=2*N));
    extern __shared__ __align__(128) unsigned char shared[];
    uint32_t mem = __cvta_generic_to_shared(shared);
    int row = blockIdx.y*M, col = blockIdx.x*N;
    int tid = threadIdx.x, lane = tid%32, warp = tid/32;
    int y = (warp/(N/16))*16, x = (warp%(N/16))*16;
#pragma unroll
    for (int s=0; s<Steps; ++s) {
        uint32_t buf = mem+s*bytes;
        if (!Full && s==Steps-1) {
            // K=200 needs one last MMA. Load 8 elements and zero 8.
            if (tid<M*2) {
                int r = tid/2, v = tid%2, t = s*64+8*v;
                copy<false>(buf+16*word<64>(r,v),a,(row+r)*K+t,row+r<m && t<K);
            }
            if (tid<N*2) {
                int r = tid/(N/8), v = tid%(N/8), t = s*64+r;
                copy<false>(buf+128*M+16*word<N>(r,v),b,t*n+col+8*v,t<K && col+8*v<n);
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
            continue;
        }
#pragma unroll
        for (int i=0; i<M*8; i+=threads) {
            int r = (tid+i)/8, v = (tid+i)%8, t = s*64+v*8;
            copy<Full>(buf+16*word<64>(r,v),a,(row+r)*K+t,row+r<m);
        }
#pragma unroll
        for (int i=0; i<N*8; i+=threads) {
            int r = (tid+i)/(N/8), v = (tid+i)%(N/8), t = s*64+r;
            copy<Full>(buf+128*M+16*word<N>(r,v),b,t*n+col+8*v,col+8*v<n);
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    float acc[2][4] = {};
#pragma unroll
    for (int s=0; s<Steps; ++s) {
        switch (Steps-1-s) {
            case 3: asm volatile("cp.async.wait_group 3;" ::: "memory"); break;
            case 2: asm volatile("cp.async.wait_group 2;" ::: "memory"); break;
            case 1: asm volatile("cp.async.wait_group 1;" ::: "memory"); break;
            default: asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        __syncthreads();
#pragma unroll
        for (int q=0; q<4; ++q) {
            if (s*64+16*q>=K) continue;
            uint32_t av[4], buf = mem+s*bytes;
            uint32_t pa = buf + 16*word<64>(y+lane%16,2*q+lane/16);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(av[0]),"=r"(av[1]),"=r"(av[2]),"=r"(av[3]) : "r"(pa) : "memory");
            uint32_t bv[4], pb = buf + M*128 + 16*word<N>(16*q+lane%16,x/8+lane/16);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                         : "=r"(bv[0]),"=r"(bv[1]),"=r"(bv[2]),"=r"(bv[3]) : "r"(pb) : "memory");
#pragma unroll
            for (int j=0; j<2; ++j) {
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                             "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                             : "+f"(acc[j][0]),"+f"(acc[j][1]),"+f"(acc[j][2]),"+f"(acc[j][3])
                             : "r"(av[0]),"r"(av[1]),"r"(av[2]),"r"(av[3]),"r"(bv[2*j]),"r"(bv[2*j+1]));
            }
        }
    }
#pragma unroll
    for (int i=0; i<2; ++i) {
#pragma unroll
        for (int j=0; j<2; ++j) {
            int r = row+y+8*i+lane/4, t = col+x+8*j+2*(lane%4);
            if (Full || (r<m && t<n))
                *reinterpret_cast<float2 *>(c+r*n+t) = make_float2(acc[j][2*i],acc[j][2*i+1]);
        }
    }
}

struct Warp {
    const BF *a, *b;
    float *c;
    int m, n;
    void (*run)(const Warp &, cudaStream_t) = nullptr;
};

template<int M, int N, int K>
inline void launch_warp(const Warp &t, cudaStream_t stream) {
    constexpr int bytes = (M+N)*128*((K+63)/64);
    static_assert(bytes<=48*1024);
    warp_tile<M,N,K><<<dim3((t.n+N-1)/N,(t.m+M-1)/M),M*N/8,bytes,stream>>>(t.a,t.b,t.c,t.m,t.n);
}
} // namespace k31
