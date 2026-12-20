#include "utils/cuda_utils.cuh"
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_bf16.h>

#ifndef BM
#define BM 128  // rows of the block's tile of C
#endif
#ifndef BN
#define BN 128  // columns of the block's tile of C
#endif
#ifndef BK
#define BK 16   // width of the tiles of A and B in shared memory, along k
#endif
#ifndef WM
#define WM 64   // rows of a warp's tile of C
#endif
#ifndef WN
#define WN 32   // columns of a warp's tile of C
#endif
#define NT (32 * (BM / WM) * (BN / WN))   // one warp for each WM x WN tile of the block's tile
#define MI (WM / 16)   // 16 x 8 pieces along m in a warp's tile
#define NI (WN / 8)    // 16 x 8 pieces along n in a warp's tile

#ifndef STAGES
#define STAGES 4   // tiles of A and B in flight: the one being computed and the next STAGES - 1
#endif

// copy X[row][col] to X[row][col + 7] of a row-major matrix into dst, with 0 outside it.
// The usual case is one cp.async: the copy goes from global to shared memory without registers,
// and the thread moves on without waiting for it
__device__ __forceinline__ void copy_8(__nv_bfloat16* dst, const __nv_bfloat16* X, int rows, int cols, int row, int col){
    uint32_t addr = (uint32_t)__cvta_generic_to_shared(dst);
    if(row < rows && col + 8 <= cols && cols % 8 == 0){
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(&X[row * cols + col]));
    } else if(row >= rows || col >= cols){
        // src-size 0: nothing is read, and the 16 bytes are filled with zeros
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" :: "r"(addr), "l"(X));
    } else {
        for(int j = 0; j < 8; j++)
            dst[j] = col + j < cols ? X[row * cols + col + j] : __float2bfloat16(0.0f);
    }
}

__device__ __forceinline__ void cp_async_commit(){ asm volatile("cp.async.commit_group;\n"); }

// wait until at most n of this thread's groups of copies are still in flight
template<int n>
__device__ __forceinline__ void cp_async_wait(){ asm volatile("cp.async.wait_group %0;\n" :: "n"(n)); }

// four 8 x 8 matrices from shared memory; lanes 0-7, 8-15, 16-23, 24-31 give the row addresses of matrix 0, 1, 2, 3
__device__ __forceinline__ void ldmatrix_x4(uint32_t r[4], const __nv_bfloat16* row){
    uint32_t addr = (uint32_t)__cvta_generic_to_shared(row);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

// the same, but each matrix is transposed as it is loaded
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t r[4], const __nv_bfloat16* row){
    uint32_t addr = (uint32_t)__cvta_generic_to_shared(row);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

// column where chunk c (8 numbers, 16 bytes) of row r of a tile with W numbers in a row is stored.
// The xor gives the 8 rows that one ldmatrix square reads 8 different groups of 4 banks
template<int W>
__device__ __forceinline__ int swz(int r, int c){
    constexpr int chunks = W / 8;                         // chunks in a row
    constexpr int rows_per_128B = chunks >= 8 ? 1 : 8 / chunks;
    constexpr int span = chunks >= 8 ? 8 : chunks;
    return (c ^ ((r / rows_per_128B) % span)) * 8;
}

__global__ void bf16gemm_15(const __nv_bfloat16* A, const __nv_bfloat16* B, float* C, int M, int K, int N){
    __shared__ __align__(16) __nv_bfloat16 s_A[STAGES][BM][BK];
    __shared__ __align__(16) __nv_bfloat16 s_B[STAGES][BK][BN];

    int block_row = blockIdx.y * BM;
    int block_col = blockIdx.x * BN;

    // this warp's WM x WN tile of the block's tile
    int warp = threadIdx.x / 32;
    int warp_row = (warp / (BN / WN)) * WM;
    int warp_col = (warp % (BN / WN)) * WN;

    int lane = threadIdx.x % 32;
    int group = lane / 4;
    int t = lane % 4;

    // this lane's 4 numbers of each of the MI x NI pieces of 16 x 8
    float c[MI][NI][4] = {};

    // start copying tile kt of A and B into buffer s, 16 bytes per cp.async
    auto load_tile = [&](int kt, int s){
        int k0 = kt * BK;
        for(int i = threadIdx.x; i < BM * BK / 8; i += NT){
            int r = i / (BK / 8), c = i % (BK / 8);
            copy_8(&s_A[s][r][swz<BK>(r, c)], A, M, K, block_row + r, k0 + c * 8);
        }
        for(int i = threadIdx.x; i < BK * BN / 8; i += NT){
            int r = i / (BN / 8), c = i % (BN / 8);
            copy_8(&s_B[s][r][swz<BN>(r, c)], B, K, N, k0 + r, block_col + c * 8);
        }
    };

    int num_tiles = (K + BK - 1) / BK;

    // start the first STAGES - 1 tiles, one group of copies each
    for(int s = 0; s < STAGES - 1; s++){
        if(s < num_tiles) load_tile(s, s);
        cp_async_commit();
    }

    for(int kt = 0; kt < num_tiles; kt++){
        // this thread's copies of tile kt are done, and after the barrier every thread's are.
        // The barrier also means every warp is done computing tile kt - 1
        cp_async_wait<STAGES - 2>();
        __syncthreads();

        // start tile kt + STAGES - 1 into the buffer of tile kt - 1, which no warp reads any more
        if(kt + STAGES - 1 < num_tiles) load_tile(kt + STAGES - 1, (kt + STAGES - 1) % STAGES);
        cp_async_commit();

        int s = kt % STAGES;
        auto& s_A_kt = s_A[s];
        auto& s_B_kt = s_B[s];
        for(int kk = 0; kk < BK; kk += 16){
            uint32_t a[MI][4], b[NI][2];
            // A: rows 0-15 of columns 0-7 from lanes 0-15, the same rows of columns 8-15 from lanes 16-31
            for(int i = 0; i < MI; i++){
                int row = warp_row + i * 16 + lane % 16;
                ldmatrix_x4(a[i], &s_A_kt[row][swz<BK>(row, kk / 8 + lane / 16)]);
            }
            // B: rows 0-15 of two neighboring pieces of 8 columns, transposed
            for(int j = 0; j < NI; j += 2){
                uint32_t r[4];
                int row = kk + lane % 16;
                ldmatrix_x4_trans(r, &s_B_kt[row][swz<BN>(row, (warp_col + j * 8) / 8 + lane / 16)]);
                b[j][0] = r[0]; b[j][1] = r[1]; b[j + 1][0] = r[2]; b[j + 1][1] = r[3];
            }

            for(int i = 0; i < MI; i++)
                for(int j = 0; j < NI; j++)
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(c[i][j][0]), "+f"(c[i][j][1]), "+f"(c[i][j][2]), "+f"(c[i][j][3])
                        : "r"(a[i][0]), "r"(a[i][1]), "r"(a[i][2]), "r"(a[i][3]), "r"(b[j][0]), "r"(b[j][1]));
        }
    }

    for(int i = 0; i < MI; i++)
        for(int j = 0; j < NI; j++){
            int row = block_row + warp_row + i * 16 + group;
            int col = block_col + warp_col + j * 8 + 2 * t;
            if(row < M && col < N)         C[row * N + col] = c[i][j][0];
            if(row < M && col + 1 < N)     C[row * N + col + 1] = c[i][j][1];
            if(row + 8 < M && col < N)     C[(row + 8) * N + col] = c[i][j][2];
            if(row + 8 < M && col + 1 < N) C[(row + 8) * N + col + 1] = c[i][j][3];
        }
}

int main(){
    const int M = 4096;
    const int K = 4096;
    const int N = 4096;
    const double peak_tflops = cuda_utils::B200_BF16_TFLOPS;

    size_t size_A = (size_t)M * K * sizeof(__nv_bfloat16);
    size_t size_B = (size_t)K * N * sizeof(__nv_bfloat16);
    size_t size_C = (size_t)M * N * sizeof(float);

    // random numbers in [0, 1], rounded to BF16. h_Af and h_Bf keep the rounded values as floats
    // for the spot check, so the check measures only the error of the sums
    float *h_Af = (float*)malloc((size_t)M * K * sizeof(float));
    float *h_Bf = (float*)malloc((size_t)K * N * sizeof(float));
    __nv_bfloat16 *h_A = (__nv_bfloat16*)malloc(size_A);
    __nv_bfloat16 *h_B = (__nv_bfloat16*)malloc(size_B);
    float *h_C = (float*)malloc(size_C);
    cuda_utils::init_matrix(h_Af, M, K);
    cuda_utils::init_matrix(h_Bf, K, N);
    for (size_t i = 0; i < (size_t)M * K; i++) { h_A[i] = __float2bfloat16(h_Af[i]); h_Af[i] = __bfloat162float(h_A[i]); }
    for (size_t i = 0; i < (size_t)K * N; i++) { h_B[i] = __float2bfloat16(h_Bf[i]); h_Bf[i] = __bfloat162float(h_B[i]); }

    __nv_bfloat16 *d_A, *d_B;
    float *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, size_A));
    CUDA_CHECK(cudaMalloc(&d_B, size_B));
    CUDA_CHECK(cudaMalloc(&d_C, size_C));

    CUDA_CHECK(cudaMemcpy(d_A, h_A, size_A, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, size_B, cudaMemcpyHostToDevice));

    // one block for each BM x BN tile of C, one warp for each WM x WN tile of it
    dim3 blockDim(NT, 1, 1);
    dim3 gridDim(cuda_utils::ceil_div(N, BN), cuda_utils::ceil_div(M, BM), 1);

    // warmup: run for at least 0.5 s so the GPU clock reaches its maximum
    auto warmup_start = std::chrono::steady_clock::now();
    do {
        bf16gemm_15<<<gridDim, blockDim>>>(d_A, d_B, d_C, M, K, N);
        CUDA_CHECK(cudaDeviceSynchronize());
    } while(std::chrono::steady_clock::now() - warmup_start < std::chrono::milliseconds(500));
    CUDA_CHECK(cudaGetLastError());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    int num_iterations = 20;
    CUDA_CHECK(cudaEventRecord(start));

    for(int iter = 0; iter < num_iterations; iter++) {
        bf16gemm_15<<<gridDim, blockDim>>>(d_A, d_B, d_C, M, K, N);
    }

    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float total_ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&total_ms, start, stop));
    float avg_ms = total_ms / num_iterations;

    double flops_total = 2.0 * M * N * K;
    double achieved_tflops = (flops_total / (avg_ms * 1e-3)) / 1e12;

    printf("average time: %f ms\n", avg_ms);
    printf("achieved compute: %f TFLOPS\n", achieved_tflops);
    printf("theoretical max compute: %.2f TFLOPS (dense BF16 tensor cores)\n", peak_tflops);
    printf("percent of peak: %.1f%%\n", 100.0 * achieved_tflops / peak_tflops);

    CUDA_CHECK(cudaMemcpy(h_C, d_C, size_C, cudaMemcpyDeviceToHost));

    int num_checks = 100;
    int num_wrong = 0;
    double max_rel_err = 0.0;
    for (int t = 0; t < num_checks; t++) {
        int i = rand() % M;
        int j = rand() % N;
        double ref = 0.0;
        for (int k = 0; k < K; k++) {
            ref += (double)h_Af[(size_t)i * K + k] * h_Bf[(size_t)k * N + j];
        }
        double rel_err = fabs(h_C[(size_t)i * N + j] - ref) / fabs(ref);
        if (rel_err > max_rel_err) max_rel_err = rel_err;
        if (rel_err > 1e-3) num_wrong++;
    }
    printf("spot check: %d of %d wrong, max relative error %.2e\n", num_wrong, num_checks, max_rel_err);

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    free(h_Af);
    free(h_Bf);
    free(h_A);
    free(h_B);
    free(h_C);

    return num_wrong != 0;
}
/*

$ nvcc -O3 -arch=sm_100 cuda/bf16gemm_15.cu -o bf16gemm_15 && ./bf16gemm_15      (B200, CUDA 13.5)
average time: 0.453680 ms
achieved compute: 302.942514 TFLOPS
theoretical max compute: 2250.00 TFLOPS (dense BF16 tensor cores)
percent of peak: 13.5%
spot check: 0 of 100 wrong, max relative error 1.21e-05

*/
