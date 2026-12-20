#include "gemm.cuh"
#include <cassert>

int main(int argc, char **) {
    constexpr int m = 4096, n = 4096;
    const int k = argc > 1 ? 4096 : 1024;
    __nv_bfloat16 *a, *b;
    float *c;
    cudaStream_t stream;
    assert(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)==cudaSuccess);
    assert(cudaMalloc(&a,2*m*k)==cudaSuccess);
    assert(cudaMalloc(&b,2*k*n)==cudaSuccess);
    assert(cudaMalloc(&c,4*m*n)==cudaSuccess);
    {
        k30::Gemm p;
        std::string why;
        assert(p.init(a,b,c,m,k,n,false,{},&why) && p.packed);
        assert(!p.init(a,b,c,m,k,n,false,{},&why));
        std::vector<__nv_bfloat16> x(m*k), y(k*n);
        std::vector<float> z(m*n);
        for (int i=0; i<m*k; ++i) x[i] = __float2bfloat16((i/k%31-15)*(i%2 ? -1 : 1));
        assert(cudaMemcpyAsync(a,x.data(),2*m*k,cudaMemcpyHostToDevice,stream)==cudaSuccess);
        for (int sign : {1,-1}) {
            for (int i=0; i<k*n; ++i) y[i] = __float2bfloat16(sign*(i%n%29-14)*(i/n%2 ? -1 : 1));
            assert(cudaMemcpyAsync(b,y.data(),2*k*n,cudaMemcpyHostToDevice,stream)==cudaSuccess);
            p.run(stream);
            assert(cudaGetLastError()==cudaSuccess);
            assert(cudaMemcpyAsync(z.data(),c,4*m*n,cudaMemcpyDeviceToHost,stream)==cudaSuccess);
            assert(cudaStreamSynchronize(stream)==cudaSuccess);
            for (int i=0; i<m*n; ++i) assert(z[i]==sign*(i/n%31-15)*(i%n%29-14)*k);
        }
    }
    cudaFree(a);
    cudaFree(b);
    cudaFree(c);
    cudaStreamDestroy(stream);
    printf("packed 4096 x %d x 4096 passed\n",k);
}
