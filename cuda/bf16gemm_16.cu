#include "utils/cuda_utils.cuh"
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda.h>
#include <cuda_bf16.h>

#ifndef BM
#define BM 128  // rows of the block's tile of C
#endif
#ifndef BN
#define BN 128  // columns of the block's tile of C
#endif
#ifndef BK
#define BK 64   // width of the tiles of A and B in shared memory, along k: 16, 32 or 64
#endif
#ifndef WM
#define WM 64   // rows of a warp's tile of C
#endif
#ifndef WN
#define WN 32   // columns of a warp's tile of C
#endif
#ifndef STAGES
#define STAGES 3   // tiles of A and B in flight: the one being computed and the next STAGES - 1
#endif
#define NT (32 * (BM / WM) * (BN / WN))   // one warp for each WM x WN tile of the block's tile
#define MI (WM / 16)   // 16 x 8 pieces along m in a warp's tile
#define NI (WN / 8)    // 16 x 8 pieces along n in a warp's tile

// B arrives in boxes of 64 columns: with the 128-byte swizzle, a box row can be at most 128 bytes
#define BOX_N 64
#define A_BYTES (BM * BK * 2)
#define B_BYTES (BK * BN * 2)
#define STAGE_BYTES (A_BYTES + B_BYTES)
#define SMEM_BYTES (STAGES * STAGE_BYTES + 1024)   // + 1024 to align the first tile to 1024 bytes

// four 8 x 8 matrices from shared memory; lanes 0-7, 8-15, 16-23, 24-31 give the row addresses of matrix 0, 1, 2, 3
__device__ __forceinline__ void ldmatrix_x4(uint32_t r[4], uint32_t addr){
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

// the same, but each matrix is transposed as it is loaded
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t r[4], uint32_t addr){
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

// column where chunk c (8 numbers, 16 bytes) of row r of a tile with W numbers in a row is stored.
// For W = 16, 32 and 64 this is the order of TMA's 32-, 64- and 128-byte swizzle
template<int W>
__device__ __forceinline__ int swz(int r, int c){
    constexpr int chunks = W / 8;
    constexpr int rows_per_128B = chunks >= 8 ? 1 : 8 / chunks;
    constexpr int span = chunks >= 8 ? 8 : chunks;
    return (c ^ ((r / rows_per_128B) % span)) * 8;
}

__device__ __forceinline__ void mbar_init(uint32_t bar, int count){
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(count));
}

// one arrival, and tell the barrier to also wait for this many bytes from TMA
__device__ __forceinline__ void mbar_arrive_expect_tx(uint32_t bar, uint32_t bytes){
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(bytes) : "memory");
}

// wait until the barrier has finished the phase with this parity
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity){
    uint32_t done = 0;
    while(!done){
        asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                     : "=r"(done) : "r"(bar), "r"(parity) : "memory");
    }
}

// TMA: copy the box of the tensor map at (x, y) into shared memory, and count its bytes on the barrier.
// x is the column (the fastest dimension) and y the row; parts outside the matrix arrive as zeros
__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* map, int x, int y, uint32_t bar){
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
                 :: "r"(dst), "l"(map), "r"(x), "r"(y), "r"(bar) : "memory");
}

__global__ void __launch_bounds__(NT) bf16gemm_16(const __grid_constant__ CUtensorMap map_A, const __grid_constant__ CUtensorMap map_B,
                                                 float* C, int M, int K, int N){
    extern __shared__ uint8_t smem_raw[];
    __shared__ __align__(8) uint64_t full[STAGES];   // full[s]: the tiles of buffer s have arrived

    // the swizzle pattern repeats every 1024 bytes, so each tile starts on a multiple of 1024
    uint32_t smem = ((uint32_t)__cvta_generic_to_shared(smem_raw) + 1023) & ~1023u;
    auto tile_A = [&](int s){ return smem + s * STAGE_BYTES; };
    auto tile_B = [&](int s){ return smem + s * STAGE_BYTES + A_BYTES; };
    auto bar = [&](int s){ return (uint32_t)__cvta_generic_to_shared(&full[s]); };

    int block_row = blockIdx.y * BM;
    int block_col = blockIdx.x * BN;

    int warp = threadIdx.x / 32;
    int warp_row = (warp / (BN / WN)) * WM;
    int warp_col = (warp % (BN / WN)) * WN;

    int lane = threadIdx.x % 32;
    int group = lane / 4;
    int t = lane % 4;

    float c[MI][NI][4] = {};

    int num_tiles = (K + BK - 1) / BK;

    // thread 0 starts all copies of tile kt into buffer s: one box of A and BN / 64 boxes of B
    auto load_tile = [&](int kt, int s){
        mbar_arrive_expect_tx(bar(s), STAGE_BYTES);
        tma_load_2d(tile_A(s), &map_A, kt * BK, block_row, bar(s));
        for(int h = 0; h < BN / BOX_N; h++)
            tma_load_2d(tile_B(s) + h * BK * BOX_N * 2, &map_B, block_col + h * BOX_N, kt * BK, bar(s));
    };

    if(threadIdx.x == 0){
        for(int s = 0; s < STAGES; s++) mbar_init(bar(s), 1);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();

    if(threadIdx.x == 0)
        for(int s = 0; s < STAGES - 1 && s < num_tiles; s++) load_tile(s, s);

    for(int kt = 0; kt < num_tiles; kt++){
        int s = kt % STAGES;
        // buffer s is used for the (kt / STAGES)-th time, so its barrier finishes phase kt / STAGES
        mbar_wait(bar(s), (kt / STAGES) & 1);

        // every warp is done computing tile kt - 1, so thread 0 may refill its buffer
        __syncthreads();
        if(threadIdx.x == 0 && kt + STAGES - 1 < num_tiles)
            load_tile(kt + STAGES - 1, (kt + STAGES - 1) % STAGES);

        for(int kk = 0; kk < BK; kk += 16){
            uint32_t a[MI][4], b[NI][2];
            for(int i = 0; i < MI; i++){
                int row = warp_row + i * 16 + lane % 16;
                ldmatrix_x4(a[i], tile_A(s) + (row * BK + swz<BK>(row, kk / 8 + lane / 16)) * 2);
            }
            for(int j = 0; j < NI; j += 2){
                uint32_t r[4];
                int row = kk + lane % 16;
                int col = warp_col + j * 8 + (lane / 16) * 8;   // column of B inside the block's tile
                uint32_t box = tile_B(s) + (col / BOX_N) * BK * BOX_N * 2;
                ldmatrix_x4_trans(r, box + (row * BOX_N + swz<BOX_N>(row, (col % BOX_N) / 8)) * 2);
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

// a tensor map for TMA: a rows x cols row-major BF16 matrix, copied in boxes of box_rows x box_cols
static CUtensorMap make_map(const __nv_bfloat16* X, int rows, int cols, int box_rows, int box_cols){
    using encode_fn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                   const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                   CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
    static encode_fn encode = nullptr;
    if(!encode){
        cudaDriverEntryPointQueryResult q;
        CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&encode, 12000, cudaEnableDefault, &q));
    }
    int row_bytes = box_cols * 2;
    CUtensorMapSwizzle swizzle = row_bytes == 32 ? CU_TENSOR_MAP_SWIZZLE_32B
                               : row_bytes == 64 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B;
    cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
    cuuint64_t strides[1] = {(cuuint64_t)cols * 2};
    cuuint32_t box[2] = {(cuuint32_t)box_cols, (cuuint32_t)box_rows};
    cuuint32_t elem_strides[2] = {1, 1};
    CUtensorMap map;
    CUresult res = encode(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)X, dims, strides, box, elem_strides,
                          CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if(res != CUDA_SUCCESS){ printf("cuTensorMapEncodeTiled failed: %d\n", (int)res); exit(1); }
    return map;
}

int main(){
    const int M = 4096;
    const int K = 4096;
    const int N = 4096;
    const double peak_tflops = cuda_utils::B200_BF16_TFLOPS;

    // TMA needs every row of A and B to start on a multiple of 16 bytes
    if(K % 8 != 0 || N % 8 != 0){ printf("K and N must be multiples of 8\n"); return 1; }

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

    CUtensorMap map_A = make_map(d_A, M, K, BM, BK);
    CUtensorMap map_B = make_map(d_B, K, N, BK, BOX_N);

    // one block for each BM x BN tile of C, one warp for each WM x WN tile of it
    dim3 blockDim(NT, 1, 1);
    dim3 gridDim(cuda_utils::ceil_div(N, BN), cuda_utils::ceil_div(M, BM), 1);
    CUDA_CHECK(cudaFuncSetAttribute(bf16gemm_16, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES));

    // warmup: run for at least 0.5 s so the GPU clock reaches its maximum
    auto warmup_start = std::chrono::steady_clock::now();
    do {
        bf16gemm_16<<<gridDim, blockDim, SMEM_BYTES>>>(map_A, map_B, d_C, M, K, N);
        CUDA_CHECK(cudaDeviceSynchronize());
    } while(std::chrono::steady_clock::now() - warmup_start < std::chrono::milliseconds(500));
    CUDA_CHECK(cudaGetLastError());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    int num_iterations = 20;
    CUDA_CHECK(cudaEventRecord(start));

    for(int iter = 0; iter < num_iterations; iter++) {
        bf16gemm_16<<<gridDim, blockDim, SMEM_BYTES>>>(map_A, map_B, d_C, M, K, N);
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

$ nvcc -O3 -arch=sm_100a cuda/bf16gemm_16.cu -o bf16gemm_16 && ./bf16gemm_16      (B200, CUDA 13.5)
average time: 0.306019 ms
achieved compute: 449.118702 TFLOPS
theoretical max compute: 2250.00 TFLOPS (dense BF16 tensor cores)
percent of peak: 20.0%
spot check: 0 of 100 wrong, max relative error 1.21e-05

*/
