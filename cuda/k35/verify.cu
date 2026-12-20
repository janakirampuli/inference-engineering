#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>

using BF=__nv_bfloat16;
namespace k35 { struct Gemm; }
extern "C" k35::Gemm *bind_short(int,const BF *,const BF *,float *,int,int,int,int);
extern "C" int run_stream(k35::Gemm *,cudaStream_t);
extern "C" void free_short(k35::Gemm *);

#define CHECK(call) do { cudaError_t e=(call); if (e!=cudaSuccess) { \
    fprintf(stderr,"%s failed at %d: %s\n",#call,__LINE__,cudaGetErrorString(e)); exit(1); } } while (0)

// Separable integer inputs keep every partial sum exactly representable.
__global__ void inputs(BF *a,BF *b,int m,int k,int n,bool nt,int sign) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<m*k) a[i]=float(sign*((i/k%13-6)*(i%k%5-2)+1));
    if (i<n*k) {
        int col=nt ? i/k : i%n, s=nt ? i%k : i/n;
        b[i]=float((col%17-8)*(s%7-3)-1);
    }
}

__global__ void exact(const float *c,int size,int n,int k,int sign,int sa,int sb,int dot,int *errors) {
    int i=blockIdx.x*blockDim.x+threadIdx.x-4;
    if (i>=size+4) return;
    if (i<0 || i>=size) {
        if (__float_as_uint(c[i])!=0xababababU) atomicAdd(errors,1);
        return;
    }
    int x=i/n%13-6, y=i%n%17-8;
    if (c[i]!=float(sign*(x*y*dot-x*sa+y*sb-k))) atomicAdd(errors,1);
}

static void check(int m,int k,int n,bool nt,cudaStream_t stream) {
    BF *a,*b;
    float *out;
    int *errors;
    CHECK(cudaMalloc(&a,m*k*sizeof(BF)));
    CHECK(cudaMalloc(&b,k*n*sizeof(BF)));
    CHECK(cudaMalloc(&out,(m*n+8)*sizeof(float)));
    CHECK(cudaMalloc(&errors,sizeof(int)));
    k35::Gemm *p=bind_short(0,a,b,out+4,m,k,n,nt);
    if (!p) exit(2);
    int sa=0,sb=0,dot=0;
    for (int s=0;s<k;++s) {
        sa+=s%5-2;
        sb+=s%7-3;
        dot+=(s%5-2)*(s%7-3);
    }
    CHECK(cudaMemsetAsync(errors,0,sizeof(int),stream));
    for (int sign=-1;sign<=1;sign+=2) {
        inputs<<<(max(m,n)*k+255)/256,256,0,stream>>>(a,b,m,k,n,nt,sign);
        CHECK(cudaGetLastError());
        CHECK(cudaMemsetAsync(out,0xab,(m*n+8)*sizeof(float),stream));
        CHECK(cudaError_t(run_stream(p,stream)));
        exact<<<(m*n+8+255)/256,256,0,stream>>>(out+4,m*n,n,k,sign,sa,sb,dot,errors);
        CHECK(cudaGetLastError());
    }
    int count;
    CHECK(cudaMemcpyAsync(&count,errors,sizeof(int),cudaMemcpyDeviceToHost,stream));
    CHECK(cudaStreamSynchronize(stream));
    printf("exact %dx%dx%d/%d errors %d\n",m,k,n,nt,count);
    if (count) exit(3);
    free_short(p);
    CHECK(cudaFree(errors));
    CHECK(cudaFree(out));
    CHECK(cudaFree(b));
    CHECK(cudaFree(a));
}

int main(int argc,char **argv) {
    cudaStream_t stream;
    CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    check(1024,4096,1024,false,stream);
    check(1024,8192,1024,false,stream);
    if (argc==2 && !strcmp(argv[1],"band")) {
        CHECK(cudaStreamDestroy(stream));
        return 0;
    }
    check(4096,2048,7168,true,stream);
    check(4096,16384,7168,true,stream);
    check(4096,1536,24576,true,stream);
    check(4096,512,32768,true,stream);
    check(4096,2048,8192,false,stream);
    check(8192,2048,4096,false,stream);
    check(512,512,512,false,stream);
    CHECK(cudaStreamDestroy(stream));
}
