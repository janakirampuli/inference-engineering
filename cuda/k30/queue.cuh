#pragma once
#include "../k28/gemm.cuh"
#include "queue.h"

namespace k30 {
template<int BT>
__global__ void __cluster_dims__(2,1,1) __launch_bounds__(k26::THREADS)
queued(const __grid_constant__ CUtensorMap a, const __grid_constant__ CUtensorMap b,
       const __grid_constant__ CUtensorMap b2, const __grid_constant__ CUtensorMap c,
       const __grid_constant__ Queues work, k26::Args args) {
    k26::run<BT,2>(&a,&b,&b2,&b,&c,&work,args);
}

inline bool prepare(const k26::Gemm &g, Queues &q) {
    static_assert(k26::ITEM_WORDS == 4);
    if (!pack(g.plan,q)) return false;
    auto attr = cudaFuncAttributeMaxDynamicSharedMemorySize;
    return (g.bt ? cudaFuncSetAttribute(queued<1>,attr,k26::SMEM_BYTES)
                 : cudaFuncSetAttribute(queued<0>,attr,k26::SMEM_BYTES)) == cudaSuccess;
}

inline void enqueue(k26::Gemm &g, const k26::Maps &m, const Queues &work, cudaStream_t stream) {
    g.args.epoch = ++g.launches << 4;
    g.args.b_chunks = m.b_chunks;
    g.args.b1_chunks = m.b1_chunks;
    if (g.bt) queued<1><<<g.blocks,k26::THREADS,k26::SMEM_BYTES,stream>>>(m.a,m.b,m.b2,m.c,work,g.args);
    else queued<0><<<g.blocks,k26::THREADS,k26::SMEM_BYTES,stream>>>(m.a,m.b,m.b2,m.c,work,g.args);
}
} // namespace k30
