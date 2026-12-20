#include "gemm.cuh"
#include <cassert>

// Two independent terms in K make the exact reference depend on both
// row and column. Each product stays within the integer range of FP32.
void test(int m,int k,int n,cudaStream_t s,bool selected=true) {
    using BF=k31::BF;
    BF *a,*b;
    float *c;
    assert(cudaMalloc(&a,2*m*k)==cudaSuccess);
    assert(cudaMalloc(&b,2*k*n)==cudaSuccess);
    assert(cudaMalloc(&c,4*(m*n+8))==cudaSuccess);
    std::string why;
    k34::Gemm p;
    assert(!p.init(a+1,b,c+4,m,k,n,false,{},&why));
    assert(p.init(a,b,c+4,m,k,n,false,{},&why));
    assert(p.split_tile==selected);
    assert(!p.init(a,b,c+4,m,k,n,false,{},&why));

    std::vector<BF> x(m*k), y(k*n);
    std::vector<float> z(m*n+8,12345678);
    int dot=0,sum=0;
    for (int r=0; r<k; ++r) {
        int v=r%13-6;
        dot+=v*v;
        sum+=v;
        for (int i=0; i<m; ++i) x[i*k+r]=__float2bfloat16((i%17-8)*v+1);
        for (int j=0; j<n; ++j) y[r*n+j]=__float2bfloat16((j%19-9)*v+2);
    }
    assert(cudaMemcpyAsync(c,z.data(),4*z.size(),cudaMemcpyHostToDevice,s)==cudaSuccess);
    assert(cudaMemcpyAsync(a,x.data(),2*m*k,cudaMemcpyHostToDevice,s)==cudaSuccess);
    for (int sign : {1,-1}) {
        if (sign<0) for (auto &v:y) v=__float2bfloat16(-__bfloat162float(v));
        assert(cudaMemcpyAsync(b,y.data(),2*k*n,cudaMemcpyHostToDevice,s)==cudaSuccess);
        p.run(s);
        assert(cudaGetLastError()==cudaSuccess);
        assert(cudaMemcpyAsync(z.data(),c,4*z.size(),cudaMemcpyDeviceToHost,s)==cudaSuccess);
        assert(cudaStreamSynchronize(s)==cudaSuccess);
        for (int i=0; i<m*n; ++i) {
            int u=i/n%17-8,v=i%n%19-9;
            assert(z[i+4]==sign*(u*v*dot+(2*u+v)*sum+2*k));
        }
        for (int i=0; i<4; ++i) assert(z[i]==12345678 && z[m*n+4+i]==12345678);
    }
    assert(cudaFree(a)==cudaSuccess);
    assert(cudaFree(b)==cudaSuccess);
    assert(cudaFree(c)==cudaSuccess);
    printf("passed %dx%dx%d split=%d\n",m,k,n,selected);
}

int main() {
    cudaStream_t s;
    assert(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking)==cudaSuccess);
    test(2048,512,2048,s);
    test(1024,1024,4096,s);
    test(2048,2048,2048,s);
    test(2048,4096,2048,s);
    test(512,512,2048,s);
    test(512,512,512,s);
    test(512,1024,512,s);
    test(1000,512,1896,s);
    test(1024,256,1896,s);
    test(2560,2560,2560,s,false);
    assert(cudaStreamDestroy(s)==cudaSuccess);
}
