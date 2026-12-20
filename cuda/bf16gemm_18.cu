#include "utils/cuda_utils.cuh"
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda.h>
#include <cuda_bf16.h>

#define BM 128  // rows of a tile of C: one tcgen05.mma covers all 128
#ifndef BN
#define BN 256  // columns of a tile of C: one tcgen05.mma covers all of them (16 to 256)
#endif
#define BK 64   // width of the tiles of A and B along k: one 128-byte swizzled row of A
#ifndef STAGES
#define STAGES 4   // buffers of the tiles of A and B
#endif
// 6 warps: warps 0 to 3 copy the sums out of tensor memory (warp w reads rows 32w to 32w + 31),
// lane 0 of warp 4 issues the TMA copies, lane 0 of warp 5 issues the tcgen05.mma
#define NT 192
#define TMA_WARP 4
#define MMA_WARP 5

#define BOX_N 64   // B arrives in boxes of 64 columns, one 128-byte row each
#define A_BYTES (BM * BK * 2)
#define B_BYTES (BK * BN * 2)
#define STAGE_BYTES (A_BYTES + B_BYTES)
#define SMEM_BYTES (STAGES * STAGE_BYTES + 1024)   // + 1024 to align the first tile to 1024 bytes
#define TMEM_COLS (BN < 32 ? 32 : BN)              // a power of 2 from 32 to 512

__device__ __forceinline__ void mbar_init(uint32_t bar, int count){
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(bar), "r"(count));
}

__device__ __forceinline__ void mbar_arrive(uint32_t bar){
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(bar) : "memory");
}

__device__ __forceinline__ void mbar_arrive_expect_tx(uint32_t bar, uint32_t bytes){
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(bar), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity){
    uint32_t done = 0;
    while(!done){
        asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                     : "=r"(done) : "r"(bar), "r"(parity) : "memory");
    }
}

__device__ __forceinline__ void tma_load_2d(uint32_t dst, const CUtensorMap* map, int x, int y, uint32_t bar){
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
                 :: "r"(dst), "l"(map), "r"(x), "r"(y), "r"(bar) : "memory");
}

// shared memory descriptor of a tile with the 128-byte swizzle.
// lbo and sbo are the byte distances between groups of the swizzle pattern, see the kernel
__device__ __forceinline__ uint64_t smem_desc(uint32_t addr, uint32_t lbo, uint32_t sbo){
    return (uint64_t)((addr >> 4) & 0x3FFF)
         | ((uint64_t)((lbo >> 4) & 0x3FFF) << 16)
         | ((uint64_t)((sbo >> 4) & 0x3FFF) << 32)
         | (1ull << 46)    // descriptor version of sm_100
         | (2ull << 61);   // layout: 128-byte swizzle
}

// instruction descriptor of tcgen05.mma kind::f16: FP32 sums, BF16 A and B,
// A K-major (a row of A is contiguous), B MN-major (a row of B is contiguous), M = 128, N = BN
constexpr uint32_t IDESC = (1u << 4)            // C format: F32
                         | (1u << 7)            // A format: BF16
                         | (1u << 10)           // B format: BF16
                         | (0u << 15)           // A major: K
                         | (1u << 16)           // B major: MN
                         | ((uint32_t)(BN >> 3) << 17)
                         | ((uint32_t)(BM >> 4) << 24);

// D (in tensor memory) = A * B + (accumulate ? D : 0), issued by one thread for the whole block
__device__ __forceinline__ void umma(uint32_t tmem_d, uint64_t desc_a, uint64_t desc_b, uint32_t accumulate){
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %4, 0;\n"
                 " tcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n}\n"
                 :: "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(IDESC), "r"(accumulate));
}

// the barrier gets one arrival when all tcgen05.mma that this thread issued so far are done
__device__ __forceinline__ void umma_commit(uint32_t bar){
    asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n" :: "r"(bar) : "memory");
}

// 32 columns of 32-bit numbers from tensor memory: lane i of the warp gets row (lane of taddr) + i
__device__ __forceinline__ void tmem_load_32(uint32_t taddr, float v[32]){
    uint32_t r[32];
    asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 "
                 "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
                 "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, [%32];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
                   "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]),
                   "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]),
                   "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
                 : "r"(taddr));
    asm volatile("tcgen05.wait::ld.sync.aligned;\n" ::: "memory");
    for(int i = 0; i < 32; i++) v[i] = __uint_as_float(r[i]);
}

// one block per SM. Block b computes the tiles b, b + gridDim.x, b + 2 * gridDim.x, ... of C
__global__ void __launch_bounds__(NT) bf16gemm_18(const __grid_constant__ CUtensorMap map_A, const __grid_constant__ CUtensorMap map_B,
                                                 float* C, int M, int K, int N){
    extern __shared__ uint8_t smem_raw[];
    __shared__ __align__(8) uint64_t full[STAGES];    // full[s]: the tiles of buffer s have arrived
    __shared__ __align__(8) uint64_t empty[STAGES];   // empty[s]: the tensor core is done reading buffer s
    __shared__ __align__(8) uint64_t tmem_full;       // the sums of the current tile of C are done
    __shared__ __align__(8) uint64_t tmem_empty;      // warps 0 to 3 have read the sums out of tensor memory
    __shared__ uint32_t tmem_base;

    uint32_t smem = ((uint32_t)__cvta_generic_to_shared(smem_raw) + 1023) & ~1023u;
    auto tile_A = [&](int s){ return smem + s * STAGE_BYTES; };
    auto tile_B = [&](int s){ return smem + s * STAGE_BYTES + A_BYTES; };
    auto addr = [&](uint64_t* p){ return (uint32_t)__cvta_generic_to_shared(p); };

    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int num_k = (K + BK - 1) / BK;
    int tiles_n = (N + BN - 1) / BN;
    int num_tiles = ((M + BM - 1) / BM) * tiles_n;

    if(threadIdx.x == 0){
        for(int s = 0; s < STAGES; s++){ mbar_init(addr(&full[s]), 1); mbar_init(addr(&empty[s]), 1); }
        mbar_init(addr(&tmem_full), 1);
        mbar_init(addr(&tmem_empty), 4);   // one arrival from each of warps 0 to 3
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    // warp 0 allocates TMEM_COLS columns of tensor memory for the 128 x BN sums, and writes their address to tmem_base
    if(warp == 0){
        asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n"
                     :: "r"((uint32_t)__cvta_generic_to_shared(&tmem_base)), "r"(TMEM_COLS));
        asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n");
    }
    asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
    __syncthreads();
    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
    uint32_t tmem_d = tmem_base;

    // The three roles below run at the same time and meet only at the barriers.
    // it counts the tiles of A and B over all tiles of C: tile it goes into buffer it % STAGES,
    // and it is that buffer's (it / STAGES)-th use, so its barriers finish phase (it / STAGES) & 1
    if(warp == TMA_WARP){
        if(lane == 0){
            int it = 0;
            for(int tile = blockIdx.x; tile < num_tiles; tile += gridDim.x){
                int block_row = (tile / tiles_n) * BM, block_col = (tile % tiles_n) * BN;
                for(int kt = 0; kt < num_k; kt++, it++){
                    int s = it % STAGES;
                    // wait until the tensor core is done with the tile that used buffer s before
                    if(it >= STAGES) mbar_wait(addr(&empty[s]), ((it / STAGES) - 1) & 1);
                    mbar_arrive_expect_tx(addr(&full[s]), STAGE_BYTES);
                    tma_load_2d(tile_A(s), &map_A, kt * BK, block_row, addr(&full[s]));
                    for(int h = 0; h < BN / BOX_N; h++)
                        tma_load_2d(tile_B(s) + h * BK * BOX_N * 2, &map_B, block_col + h * BOX_N, kt * BK, addr(&full[s]));
                }
            }
        }
    } else if(warp == MMA_WARP){
        if(lane == 0){
            int it = 0, t = 0;
            for(int tile = blockIdx.x; tile < num_tiles; tile += gridDim.x, t++){
                // wait until warps 0 to 3 have read the sums of the last tile out of tensor memory
                if(t >= 1){
                    mbar_wait(addr(&tmem_empty), (t - 1) & 1);
                    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                }
                for(int kt = 0; kt < num_k; kt++, it++){
                    int s = it % STAGES;
                    mbar_wait(addr(&full[s]), (it / STAGES) & 1);
                    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
                    // 4 tcgen05.mma of 128 x BN x 16 each, with the descriptors of kernel 17
                    for(int kk = 0; kk < BK / 16; kk++){
                        uint64_t da = smem_desc(tile_A(s) + kk * 32, 16, 1024);
                        uint64_t db = smem_desc(tile_B(s) + kk * 16 * 128, BK * 128, 1024);
                        umma(tmem_d, da, db, (kt > 0 || kk > 0) ? 1u : 0u);
                    }
                    umma_commit(addr(&empty[s]));
                }
                // tmem_full gets its arrival when all the products of this tile are done
                umma_commit(addr(&tmem_full));
            }
        }
    } else {
        int t = 0;
        for(int tile = blockIdx.x; tile < num_tiles; tile += gridDim.x, t++){
            int block_row = (tile / tiles_n) * BM, block_col = (tile % tiles_n) * BN;
            mbar_wait(addr(&tmem_full), t & 1);
            __syncwarp();
            asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
            int row = block_row + warp * 32 + lane;
            for(int c0 = 0; c0 < BN; c0 += 32){
                float v[32];
                tmem_load_32(tmem_d + ((uint32_t)(warp * 32) << 16) + c0, v);
                // after the last load the tensor core may start the next tile in the same columns
                if(c0 + 32 == BN){
                    asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
                    if(lane == 0) mbar_arrive(addr(&tmem_empty));
                }
                int col = block_col + c0;
                if(row < M){
                    if(col + 32 <= N && N % 4 == 0){
                        for(int i = 0; i < 32; i += 4)
                            *reinterpret_cast<float4*>(&C[(size_t)row * N + col + i]) = make_float4(v[i], v[i + 1], v[i + 2], v[i + 3]);
                    } else {
                        for(int i = 0; i < 32; i++)
                            if(col + i < N) C[(size_t)row * N + col + i] = v[i];
                    }
                }
            }
        }
    }

    asm volatile("tcgen05.fence::before_thread_sync;\n" ::: "memory");
    __syncthreads();
    if(warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n" :: "r"(tmem_d), "r"(TMEM_COLS));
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

    // one block per SM, or one per tile of C if there are fewer tiles than SMs
    int num_sms;
    CUDA_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, 0));
    int num_tiles = cuda_utils::ceil_div(M, BM) * cuda_utils::ceil_div(N, BN);
    dim3 blockDim(NT, 1, 1);
    dim3 gridDim(num_tiles < num_sms ? num_tiles : num_sms, 1, 1);
    CUDA_CHECK(cudaFuncSetAttribute(bf16gemm_18, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES));

    // warmup: run for at least 0.5 s so the GPU clock reaches its maximum
    auto warmup_start = std::chrono::steady_clock::now();
    do {
        bf16gemm_18<<<gridDim, blockDim, SMEM_BYTES>>>(map_A, map_B, d_C, M, K, N);
        CUDA_CHECK(cudaDeviceSynchronize());
    } while(std::chrono::steady_clock::now() - warmup_start < std::chrono::milliseconds(500));
    CUDA_CHECK(cudaGetLastError());

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    int num_iterations = 20;
    CUDA_CHECK(cudaEventRecord(start));

    for(int iter = 0; iter < num_iterations; iter++) {
        bf16gemm_18<<<gridDim, blockDim, SMEM_BYTES>>>(map_A, map_B, d_C, M, K, N);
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

$ nvcc -O3 -gencode arch=compute_100a,code=sm_100a cuda/bf16gemm_18.cu -o bf16gemm_18 && ./bf16gemm_18      (B200, CUDA 13.5)
average time: 0.121302 ms
achieved compute: 1133.027454 TFLOPS
theoretical max compute: 2250.00 TFLOPS (dense BF16 tensor cores)
percent of peak: 50.4%
spot check: 0 of 100 wrong, max relative error 1.21e-05

*/
