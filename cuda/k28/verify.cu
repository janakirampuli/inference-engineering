#include "gemm.cuh"
#include <cassert>

using BF = __nv_bfloat16;

static void check(cudaError_t err) {
    if (err != cudaSuccess) {
        fprintf(stderr, "%s\n", cudaGetErrorString(err));
        std::exit(1);
    }
}

// Exact signed integers. Changing the sign of B between calls catches stale outputs.
static void test(int m, int k, int n, bool nt, cudaStream_t stream) {
    BF *a, *b;
    float *c;
    check(cudaMalloc(&a, m*k*sizeof(BF)));
    check(cudaMalloc(&b, k*n*sizeof(BF)));
    check(cudaMalloc(&c, m*n*sizeof(float)));
    {
        k28::Gemm gemm;
        std::string why;
        assert(!gemm.init(a+1,b,c,m,k,n,nt,{},&why));
        assert(gemm.init(a,b,c,m,k,n,nt,{},&why));
        assert(!gemm.init(a,b,c,m,k,n,nt,{},&why));
        std::vector<BF> x(m*k), y(k*n);
        std::vector<float> z(m*n);
        for (int i=0; i<m*k; i++)
            x[i] = __float2bfloat16(((i/k)%5-2)*(i%2 ? -1 : 1));
        check(cudaMemcpyAsync(a,x.data(),m*k*sizeof(BF),cudaMemcpyHostToDevice,stream));
        for (int sign : {1,-1}) {
            for (int i=0; i<k*n; i++) {
                int col = nt ? i/k : i%n, t = nt ? i%k : i/n;
                y[i] = __float2bfloat16(sign*(col%7-3)*(t%2 ? -1 : 1));
            }
            check(cudaMemcpyAsync(b,y.data(),k*n*sizeof(BF),cudaMemcpyHostToDevice,stream));
            if (sign == 1) check(cudaMemsetAsync(c,0xff,m*n*sizeof(float),stream));
            gemm.run(stream);
            check(cudaGetLastError());
            check(cudaMemcpyAsync(z.data(),c,m*n*sizeof(float),cudaMemcpyDeviceToHost,stream));
            check(cudaStreamSynchronize(stream));
            for (int i=0; i<m*n; i++)
                assert(z[i] == sign*((i/n)%5-2)*((i%n)%7-3)*k);
        }
        printf("pass %dx%dx%d/%d\n",m,k,n,int(nt));
    }
    check(cudaFree(c));
    check(cudaFree(b));
    check(cudaFree(a));
}

int main() {
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    test(128,128,128,false,stream);
    test(129,136,528,false,stream);
    test(512,512,512,false,stream);
    test(512,384,1024,false,stream);
    test(128,1536,24576,true,stream);
    test(128,512,32768,true,stream);
    test(300,200,520,false,stream);
    check(cudaStreamDestroy(stream));
}
