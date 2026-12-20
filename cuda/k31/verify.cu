#include "gemm.cuh"
#include <cassert>

// Use exact integer products so that no tolerance can hide a missing row
// or a stale tile. Reuse the same setup after reversing the sign of B.
void test(int m, int k, int n, cudaStream_t stream, bool nt=false) {
    using BF=k31::BF;
    BF *a, *b;
    float *c;
    assert(cudaMalloc(&a,2*m*k)==cudaSuccess);
    assert(cudaMalloc(&b,2*k*n)==cudaSuccess);
    assert(cudaMalloc(&c,4*m*n)==cudaSuccess);
    k31::Gemm p;
    std::string why;
    assert(!p.init(a+1,b,c,m,k,n,nt,{},&why));
    assert(p.init(a,b,c,m,k,n,nt,{},&why));
    assert(p.selected!=k31::Path::previous);
    assert(!p.init(a,b,c,m,k,n,nt,{},&why));
    std::vector<BF> x(m*k), y(k*n);
    std::vector<float> z(m*n);
    int dot=0;
    for (int i=0; i<k; ++i) dot+=(i%11-5)*(i%7-3);
    assert(dot!=0);
    for (int i=0; i<m*k; ++i) x[i]=__float2bfloat16((i/k%9-4)*((i%k)%11-5));
    assert(cudaMemcpyAsync(a,x.data(),2*m*k,cudaMemcpyHostToDevice,stream)==cudaSuccess);
    assert(cudaMemsetAsync(c,0xff,4*m*n,stream)==cudaSuccess);
    for (int sign : {1,-1}) {
        for (int i=0; i<k*n; ++i) {
            int r=nt ? i%k : i/n, col=nt ? i/k : i%n;
            y[i]=__float2bfloat16(sign*(r%7-3)*(col%13-6));
        }
        assert(cudaMemcpyAsync(b,y.data(),2*k*n,cudaMemcpyHostToDevice,stream)==cudaSuccess);
        p.run(stream);
        assert(cudaGetLastError()==cudaSuccess);
        assert(cudaMemcpyAsync(z.data(),c,4*m*n,cudaMemcpyDeviceToHost,stream)==cudaSuccess);
        assert(cudaStreamSynchronize(stream)==cudaSuccess);
        for (int i=0; i<m*n; ++i) assert(z[i]==sign*(i/n%9-4)*((i%n)%13-6)*dot);
    }
    printf("passed %dx%dx%d\n",m,k,n);
    cudaFree(a);
    cudaFree(b);
    cudaFree(c);
}

int main() {
    cudaStream_t stream;
    assert(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)==cudaSuccess);
    test(8,8,8,stream);
    test(64,128,96,stream);
    test(128,256,160,stream);
    test(67,200,40,stream);
    test(512,512,512,stream);
    test(512,1024,512,stream);
    test(512,512,2048,stream);
    test(1001,1008,1000,stream);
    test(1024,4096,1024,stream);
    test(1000,512,1896,stream);
    test(128,2048,7168,stream,true);
    test(4096,4096,136,stream);
    assert(cudaStreamDestroy(stream)==cudaSuccess);
}
