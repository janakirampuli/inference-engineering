// Replay the exact kernel chosen by DeepGEMM. Keep its tensor maps and launch
// attributes. Load a locally compiled cubin only when its full symbol matches.
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>

#define DRIVER(call) do { auto rc = (call); if (rc != CUDA_SUCCESS) { \
    const char *why = nullptr; cuGetErrorString(rc, &why); \
    fprintf(stderr, "%s: %s\n", #call, why); exit(3); } } while (0)

struct Replay {
    CUgraphExec exec{};
    CUmodule module{};
};

extern "C" void begin(CUstream stream) {
    DRIVER(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL));
}

extern "C" Replay *end_capture(CUstream stream, const char *folder, const char *key) {
    CUgraph graph;
    DRIVER(cuStreamEndCapture(stream, &graph));
    CUgraphNode node;
    size_t n = 0;
    DRIVER(cuGraphGetNodes(graph, nullptr, &n));
    if (n != 1) { fprintf(stderr, "expected one kernel, got %zu nodes\n", n); exit(2); }
    DRIVER(cuGraphGetNodes(graph, &node, &n));
    CUDA_KERNEL_NODE_PARAMS p{};
    DRIVER(cuGraphKernelNodeGetParams(node, &p));
    CUfunction func = p.func;
    if (!func) DRIVER(cuKernelGetFunction(&func, p.kern));
    const char *symbol = nullptr;
    DRIVER(cuFuncGetName(&symbol, func));
    if (!strstr(symbol, "sm100_bf16_gemm_impl")) { fprintf(stderr, "unexpected %s\n", symbol); exit(2); }

    auto *h = new Replay;
    if (*folder) {
        bool found = false;
        for (const auto &f : std::filesystem::directory_iterator(folder)) {
            if (f.path().extension() != ".cubin" || !f.path().filename().string().starts_with(key)) continue;
            DRIVER(cuModuleLoad(&h->module, f.path().c_str()));
            auto lookup = cuModuleGetFunction(&func, h->module, symbol);
            if (lookup == CUDA_ERROR_NOT_FOUND) { DRIVER(cuModuleUnload(h->module)); continue; }
            DRIVER(lookup);
            DRIVER(cuFuncSetAttribute(func, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, p.sharedMemBytes));
            p.func = func;
            p.kern = nullptr;
            p.ctx = nullptr;
            DRIVER(cuGraphKernelNodeSetParams(node, &p));
            printf("loaded %s\n", f.path().c_str());
            found = true;
            break;
        }
        if (!found) { fprintf(stderr, "no match for %s %s\n", key, symbol); exit(2); }
    }
    int regs, local;
    DRIVER(cuFuncGetAttribute(&regs, CU_FUNC_ATTRIBUTE_NUM_REGS, func));
    DRIVER(cuFuncGetAttribute(&local, CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES, func));
    printf("config %s regs=%d local=%d shared=%u\n", *folder ? folder : "dg", regs, local, p.sharedMemBytes);
    fflush(stdout);
    DRIVER(cuGraphInstantiateWithFlags(&h->exec, graph, 0));
    DRIVER(cuGraphDestroy(graph));
    return h;
}

extern "C" void replay(Replay *h, CUstream stream) { DRIVER(cuGraphLaunch(h->exec, stream)); }
extern "C" void release(Replay *h) {
    DRIVER(cuGraphExecDestroy(h->exec));
    if (h->module) DRIVER(cuModuleUnload(h->module));
    delete h;
}
