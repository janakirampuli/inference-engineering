#include "tile.cuh"
#include <cassert>

// Exercise one full and one partial tile per specialization. The signed
// integer product is exact and changes sign between launches on the stream.
template<int W, int Stages, int Steps>
void test(cudaStream_t stream) {
    constexpr int m = 131, n = W+8, k = Steps*64;
    __nv_bfloat16 *a, *b;
    float *c;
    assert(cudaMalloc(&a,2*m*k)==cudaSuccess);
    assert(cudaMalloc(&b,2*k*n)==cudaSuccess);
    assert(cudaMalloc(&c,4*m*n)==cudaSuccess);
    k27::Kernel p{};
    p.g = k27::grid(m,k,n,1,W,148);
    p.a = k26::map_2d(a,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,m,k,128,64);
    p.b = k26::map_2d(b,CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,k,n,64,64);
    p.c = k26::map_2d(c,CU_TENSOR_MAP_DATA_TYPE_FLOAT32,m,n,32,32);
    assert((k30::bind<W,Stages,Steps>(p)));
    std::vector<__nv_bfloat16> x(m*k), y(k*n);
    std::vector<float> z(m*n);
    int total = 0;
    for (int i=0; i<k; i++) total += (i%11-5)*(i%7-3);
    for (int i=0; i<m*k; i++) x[i] = __float2bfloat16((i/k%9-4)*((i%k)%11-5));
    assert(cudaMemcpyAsync(a,x.data(),2*m*k,cudaMemcpyHostToDevice,stream)==cudaSuccess);
    for (int sign : {1,-1}) {
        for (int i=0; i<k*n; i++) y[i] = __float2bfloat16(sign*(i/n%7-3)*((i%n)%13-6));
        assert(cudaMemcpyAsync(b,y.data(),2*k*n,cudaMemcpyHostToDevice,stream)==cudaSuccess);
        if (sign == 1) assert(cudaMemsetAsync(c,0xff,4*m*n,stream)==cudaSuccess);
        p.run(p,stream);
        assert(cudaGetLastError()==cudaSuccess);
        assert(cudaMemcpyAsync(z.data(),c,4*m*n,cudaMemcpyDeviceToHost,stream)==cudaSuccess);
        assert(cudaStreamSynchronize(stream)==cudaSuccess);
        for (int i=0; i<m*n; i++) assert(z[i]==sign*(i/n%9-4)*((i%n)%13-6)*total);
    }
    printf("passed W=%d stages=%d steps=%d dot=%d\n",W,Stages,Steps,total);
    cudaFree(a);
    cudaFree(b);
    cudaFree(c);
}

int main() {
    cudaStream_t stream;
    assert(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)==cudaSuccess);
    test<64,9,16>(stream);
    test<128,6,4>(stream);
    test<128,6,6>(stream);
    test<128,6,8>(stream);
    test<128,7,16>(stream);
    test<128,7,24>(stream);
    assert(cudaStreamDestroy(stream)==cudaSuccess);
}
