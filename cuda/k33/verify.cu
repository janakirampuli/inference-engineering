#include "gemm.cuh"
#include <cassert>

// Separable integer inputs make the full result exact. The guard words
// check both ends of a buffer aligned to 16 bytes but not 32.
void test(int m,int k,int n,bool nt,cudaStream_t stream,bool fast=true) {
    using BF=k31::BF;
    BF *a,*b;
    float *base;
    assert(cudaMalloc(&a,2*m*k)==cudaSuccess);
    assert(cudaMalloc(&b,2*k*n)==cudaSuccess);
    assert(cudaMalloc(&base,4*(m*n+8))==cudaSuccess);
    k33::Gemm plan;
    std::string why;
    assert(!plan.init(a+1,b,base+4,m,k,n,nt,{},&why));
    assert(plan.init(a,b,base+4,m,k,n,nt,{},&why));
    assert(bool(plan.fast.run)==fast);
    assert(!plan.init(a,b,base+4,m,k,n,nt,{},&why));

    int dot=0;
    for (int i=0; i<k; ++i) dot+=(i%13-6)*(i%7-3);
    assert(dot);
    std::vector<BF> x(m*k), y(k*n);
    std::vector<float> z(m*n+8,123456);
    for (int i=0; i<m*k; ++i) x[i]=__float2bfloat16((i/k%9-4)*((i%k)%13-6));
    assert(cudaMemcpyAsync(a,x.data(),2*m*k,cudaMemcpyHostToDevice,stream)==cudaSuccess);
    assert(cudaMemcpyAsync(base,z.data(),4*z.size(),cudaMemcpyHostToDevice,stream)==cudaSuccess);
    for (int sign : {1,-1}) {
        for (int i=0; i<k*n; ++i) {
            int r=nt ? i%k : i/n, col=nt ? i/k : i%n;
            y[i]=__float2bfloat16(sign*(r%7-3)*(col%13-6));
        }
        assert(cudaMemcpyAsync(b,y.data(),2*k*n,cudaMemcpyHostToDevice,stream)==cudaSuccess);
        plan.run(stream);
        assert(cudaGetLastError()==cudaSuccess);
        assert(cudaMemcpyAsync(z.data(),base,4*z.size(),cudaMemcpyDeviceToHost,stream)==cudaSuccess);
        assert(cudaStreamSynchronize(stream)==cudaSuccess);
        for (int i=0; i<m*n; ++i) assert(z[i+4]==sign*(i/n%9-4)*((i%n)%13-6)*dot);
        for (int i=0; i<4; ++i) assert(z[i]==123456 && z[m*n+4+i]==123456);
    }
    assert(cudaFree(a)==cudaSuccess);
    assert(cudaFree(b)==cudaSuccess);
    assert(cudaFree(base)==cudaSuccess);
    printf("passed %dx%dx%d NT=%d K33=%d\n",m,k,n,nt,fast);
}

int main() {
    cudaStream_t s;
    assert(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking)==cudaSuccess);
    test(2560,2560,2560,false,s);
    test(128,512,32768,true,s);
    test(128,7168,4096,true,s);
    test(4096,7168,256,true,s);
    test(1536,1536,1536,false,s,false);
    assert(cudaStreamDestroy(s)==cudaSuccess);
}
