#include "gemm.cuh"
#include <cassert>

// Every dot product is an exactly representable integer. Poison the output,
// then reuse the same plan with the sign of B reversed on a nondefault stream.
void test(int m, int k, int n, cudaStream_t stream, bool nt=false, bool offset=false) {
    using BF=k31::BF;
    BF *a, *b;
    float *base;
    assert(cudaMalloc(&a,2*m*k)==cudaSuccess);
    assert(cudaMalloc(&b,2*k*n)==cudaSuccess);
    assert(cudaMalloc(&base,4*(m*n+4))==cudaSuccess);
    float *c=base+(offset ? 4 : 0);
    k32::Gemm p;
    std::string why;
    assert(!p.init(a+1,b,c,m,k,n,nt,{},&why));
    assert(p.init(a,b,c,m,k,n,nt,{},&why));
    assert(bool(p.pair.run)==!offset);
    assert(!p.init(a,b,c,m,k,n,nt,{},&why));
    std::vector<BF> x(m*k), y(k*n);
    std::vector<float> z(m*n);
    int dot=0;
    for (int i=0; i<k; ++i) dot+=(i%11-5)*(i%7-3);
    assert(dot);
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
    printf("passed %dx%dx%d offset=%d\n",m,k,n,offset);
    cudaFree(a);
    cudaFree(b);
    cudaFree(base);
}

int main() {
    cudaStream_t s;
    assert(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking)==cudaSuccess);
    test(1001,1008,1000,s);
    test(1001,1008,1000,s,false,true);
    test(4096,4096,136,s);
    test(1000,512,1896,s);
    test(1024,256,1896,s);
    test(1024,8192,1024,s);
    test(1536,1536,1536,s);
    test(2048,2048,2048,s);
    test(128,2048,7168,s,true);
    test(4096,7168,576,s,true);
    assert(cudaStreamDestroy(s)==cudaSuccess);
}
