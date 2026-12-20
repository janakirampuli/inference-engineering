// C interface of kernel 26 and of the two cuBLAS calls, built as a shared library (libk26.so).
// dg_bench.py loads it beside DeepGEMM, so that one program times all of them on the same A, B and C.
//
// A method is opened for one size and one set of addresses: "blas" (cublasGemmEx), "lt" (cublasLtMatmul with the
// fastest plan of its heuristic, chosen by k26c_tune as the bench chooses it) or "k26" with the options of the bench
// ("k26:sg1:tc128"). bt 0: B is K x N row-major. bt 1: B is N x K row-major. C is M x N, FP32.
// Every call returns an error as text in msg and never ends the process.
#include <cublasLt.h>
#include <cublas_v2.h>
#include <nvml.h>
#include <algorithm>
#include <cstring>
#include <string>
#include <vector>

#include "k26.cuh"
#include "opts26.h"

using bf = __nv_bfloat16;

namespace {
cublasHandle_t g_blas = nullptr;
cublasLtHandle_t g_lt = nullptr;
unsigned char *g_ws = nullptr;
const uint64_t g_ws_bytes = 64ull << 20;
cudaEvent_t g_ev_a = nullptr, g_ev_b = nullptr;
std::vector<int> g_g0, g_g1; // the two lists of clusters of k26::l2_groups, measured when a method first asks
bool g_groups_done = false;
nvmlDevice_t g_nvml{};
bool g_nvml_ok = false;

struct Handle {
    int kind = 0; // 0 blas, 1 lt, 2 k26
    int M = 0, K = 0, N = 0, bt = 0;
    const bf *A = nullptr, *B = nullptr;
    float *C = nullptr;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulHeuristicResult_t cand[8];
    int found = 0, pick = 0;
    k26::Gemm g;
    k26::Maps maps;
    bool has_plan = false;
    int status = 0; // the first cuBLAS error of a launch
};

void put(char *msg, int len, const std::string &s) {
    if (!msg || len <= 0) return;
    strncpy(msg, s.c_str(), (size_t)len - 1);
    msg[len - 1] = 0;
}

void launch(Handle &h) {
    const float one = 1, zero = 0;
    if (h.kind == 0) {
        const cublasStatus_t s =
            cublasGemmEx(g_blas, h.bt ? CUBLAS_OP_T : CUBLAS_OP_N, CUBLAS_OP_N, h.N, h.M, h.K, &one, h.B, CUDA_R_16BF, h.bt ? h.K : h.N, h.A,
                         CUDA_R_16BF, h.K, &zero, h.C, CUDA_R_32F, h.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (s != CUBLAS_STATUS_SUCCESS && !h.status) h.status = (int)s;
    } else if (h.kind == 1) {
        const cublasStatus_t s =
            cublasLtMatmul(g_lt, h.op, &one, h.B, h.lb, h.A, h.la, &zero, h.C, h.lc, h.C, h.lc, &h.cand[h.pick].algo, g_ws, g_ws_bytes, 0);
        if (s != CUBLAS_STATUS_SUCCESS && !h.status) h.status = (int)s;
    } else k26::gemm_launch(h.g, h.maps);
}

// microseconds per launch of count launches in a row, between two events of the stream
double time_row(Handle &h, long count) {
    cudaEventRecord(g_ev_a);
    for (long i = 0; i < count; i++) launch(h);
    cudaEventRecord(g_ev_b);
    cudaEventSynchronize(g_ev_b);
    float t = 0;
    cudaEventElapsedTime(&t, g_ev_a, g_ev_b);
    return 1000.0 * t / (double)count;
}

void free_handle(Handle *h) {
    if (!h) return;
    if (h->op) cublasLtMatmulDescDestroy(h->op);
    if (h->la) cublasLtMatrixLayoutDestroy(h->la);
    if (h->lb) cublasLtMatrixLayoutDestroy(h->lb);
    if (h->lc) cublasLtMatrixLayoutDestroy(h->lc);
    if (h->pref) cublasLtMatmulPreferenceDestroy(h->pref);
    if (h->has_plan) k26::gemm_free(h->g);
    delete h;
}
} // namespace

extern "C" {

// Makes the handles of cuBLAS in the current context. Returns the version of cuBLAS, or -1 with the reason in msg
int k26c_init(char *msg, int len) {
    if (!g_blas) {
        if (cublasCreate(&g_blas) != CUBLAS_STATUS_SUCCESS) { put(msg, len, "cublasCreate failed"); return -1; }
        if (cublasLtCreate(&g_lt) != CUBLAS_STATUS_SUCCESS) { put(msg, len, "cublasLtCreate failed"); return -1; }
        if (cudaMalloc(&g_ws, g_ws_bytes) != cudaSuccess) { put(msg, len, "no memory for the workspace of cuBLASLt"); return -1; }
        if (cudaEventCreate(&g_ev_a) != cudaSuccess || cudaEventCreate(&g_ev_b) != cudaSuccess) { put(msg, len, "cudaEventCreate failed"); return -1; }
    }
    if (!g_nvml_ok) {
        int dev = 0;
        cudaGetDevice(&dev);
        g_nvml_ok = nvmlInit() == NVML_SUCCESS && nvmlDeviceGetHandleByIndex((unsigned)dev, &g_nvml) == NVML_SUCCESS;
    }
    int v = 0;
    cublasGetVersion(g_blas, &v);
    return v;
}

// the clock of the SMs in MHz as NVML reports it now, 0 if NVML is not there
int k26c_clock() {
    unsigned int clk = 0;
    if (g_nvml_ok) nvmlDeviceGetClockInfo(g_nvml, NVML_CLOCK_SM, &clk);
    return (int)clk;
}
// the power draw of the device in watts as NVML reports it now
int k26c_watts() {
    unsigned int p = 0;
    if (g_nvml_ok) nvmlDeviceGetPowerUsage(g_nvml, &p);
    return (int)(p / 1000);
}

// Opens a method for one size. Returns null with the reason in msg if the method does not take the size.
// For k26 msg holds the description of the plan
void *k26c_open(const char *method, const void *A, const void *B, void *C, int M, int K, int N, int bt, char *msg, int len) {
    if (!g_blas) { put(msg, len, "call k26c_init first"); return nullptr; }
    const std::string name = method ? method : "";
    Handle *h = new Handle;
    h->M = M, h->K = K, h->N = N, h->bt = bt ? 1 : 0;
    h->A = (const bf *)A, h->B = (const bf *)B, h->C = (float *)C;
    if (name == "blas") {
        h->kind = 0;
        return h;
    }
    if (name == "lt") {
        h->kind = 1;
        bool ok = cublasLtMatmulDescCreate(&h->op, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS;
        if (ok && bt) {
            const cublasOperation_t t = CUBLAS_OP_T;
            ok = cublasLtMatmulDescSetAttribute(h->op, CUBLASLT_MATMUL_DESC_TRANSA, &t, sizeof(t)) == CUBLAS_STATUS_SUCCESS;
        }
        ok = ok && cublasLtMatrixLayoutCreate(&h->lb, CUDA_R_16BF, bt ? K : N, bt ? N : K, bt ? K : N) == CUBLAS_STATUS_SUCCESS;
        ok = ok && cublasLtMatrixLayoutCreate(&h->la, CUDA_R_16BF, K, M, K) == CUBLAS_STATUS_SUCCESS;
        ok = ok && cublasLtMatrixLayoutCreate(&h->lc, CUDA_R_32F, N, M, N) == CUBLAS_STATUS_SUCCESS;
        ok = ok && cublasLtMatmulPreferenceCreate(&h->pref) == CUBLAS_STATUS_SUCCESS;
        ok = ok && cublasLtMatmulPreferenceSetAttribute(h->pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &g_ws_bytes, sizeof(g_ws_bytes)) ==
                       CUBLAS_STATUS_SUCCESS;
        if (!ok) {
            put(msg, len, "cuBLASLt did not take the description of the product");
            free_handle(h);
            return nullptr;
        }
        if (cublasLtMatmulAlgoGetHeuristic(g_lt, h->op, h->lb, h->la, h->lc, h->lc, h->pref, 8, h->cand, &h->found) != CUBLAS_STATUS_SUCCESS ||
            h->found < 1) {
            put(msg, len, "the heuristic of cuBLASLt offers no plan");
            free_handle(h);
            return nullptr;
        }
        h->pick = 0;
        return h;
    }
    if (starts(name, "k26")) {
        h->kind = 2;
        K26Opt x;
        if (!k26_options(name, x)) {
            put(msg, len, "bad option in " + name);
            free_handle(h);
            return nullptr;
        }
        if (x.g2) {
            if (!g_groups_done) {
                const std::vector<std::vector<int>> lists = k26::l2_groups(k26::device_clusters(), false);
                if (lists.size() == 2) g_g0 = lists[0], g_g1 = lists[1];
                g_groups_done = true;
            }
            if (!g_g0.empty() && !g_g1.empty()) x.o.groups = {g_g0, g_g1};
        }
        std::string why;
        if (!k26::gemm_init(h->g, M, N, K, h->bt, x.o, &why)) {
            put(msg, len, why);
            free_handle(h);
            return nullptr;
        }
        h->has_plan = true;
        if (x.st >= 0) h->g.args.stagger = x.st;
        if (x.pc >= 0) h->g.args.pace = x.pc;
        if (x.df >= 0) h->g.args.defer = x.df;
        if (x.rm >= 0) h->g.args.raise_mode = x.rm;
        if (x.zm >= 0) h->g.args.zmode = x.zm;
        if (x.su == 3) h->g.args.step_units = 3; // two units are only right for the plans that get them by default
        if (x.ci == 1 || x.ci == 2) h->g.args.issuers = x.ci;
        h->maps = k26::make_maps(h->A, h->B, h->C, M, N, K, h->bt);
        put(msg, len, k26::describe(h->g.plan));
        return h;
    }
    put(msg, len, "unknown method " + name);
    free_handle(h);
    return nullptr;
}

// one launch. It returns when the launch is queued, not when it is done
void k26c_launch(void *p) { launch(*(Handle *)p); }

// microseconds per launch, for count launches in a row with one wait at the end
double k26c_time(void *p, long count) { return time_row(*(Handle *)p, count); }

// lt: times every plan of the heuristic and keeps the fastest, as the bench does. Returns the plan, or -1
int k26c_tune(void *p) {
    Handle &h = *(Handle *)p;
    if (h.kind != 1) return -1;
    double best = 1e30;
    int winner = -1;
    for (int i = 0; i < h.found; i++) {
        if (h.cand[i].state != CUBLAS_STATUS_SUCCESS) continue;
        h.pick = i;
        h.status = 0;
        const double e = time_row(h, 3);
        if (h.status) continue;
        const long c = std::min(20000L, std::max(3L, (long)(12000.0 / e)));
        time_row(h, c);
        double tr[3];
        for (double &v : tr) v = time_row(h, c);
        std::sort(tr, tr + 3);
        if (tr[1] < best) best = tr[1], winner = i;
    }
    h.status = 0;
    h.pick = winner < 0 ? 0 : winner;
    return winner;
}

// lt: uses plan i of the heuristic from now on, and forgets the errors of earlier launches, as k26c_tune does for
// each plan. Returns i, or -1 if the handle has no such plan.
// dg_bench.py picks the plan with it, from times that it takes the way it takes the times that it reports
int k26c_set_plan(void *p, int i) {
    Handle &h = *(Handle *)p;
    if (h.kind != 1 || i < 0 || i >= h.found || h.cand[i].state != CUBLAS_STATUS_SUCCESS) return -1;
    h.pick = i;
    h.status = 0;
    return i;
}

// plans that the heuristic of cuBLASLt offered (lt), else 0
int k26c_found(void *p) { return ((Handle *)p)->found; }
// the first cuBLAS error of a launch since the handle was opened, 0 if none
int k26c_status(void *p) { return ((Handle *)p)->status; }

void k26c_close(void *p) {
    cudaDeviceSynchronize();
    free_handle((Handle *)p);
}

} // extern "C"
