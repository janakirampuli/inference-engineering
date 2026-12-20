// Inspect the same cuBLASLt heuristic indices as the K36 suite.
// Keep loaded modules only in the job's temporary directory.
#include <cuda_runtime_api.h>
#include <cupti.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>

extern "C" {
int k26c_init(char *,int);
void *k26c_open(const char *,const void *,const void *,void *,int,int,int,int,char *,int);
int k26c_set_plan(void *,int);
void k26c_launch(void *);
void k26c_close(void *);
}

static void CUPTIAPI record(void *,CUpti_CallbackDomain domain,CUpti_CallbackId id,const void *data) {
    if (domain==CUPTI_CB_DOMAIN_RESOURCE) {
        auto *r=static_cast<const CUpti_ResourceData *>(data);
        auto *m=static_cast<const CUpti_ModuleResourceData *>(r->resourceDescriptor);
        if (!m || !m->pCubin || !memmem(m->pCubin,m->cubinSize,"nvjet_sm100_tss",15)) return;
        char path[96];
        snprintf(path,sizeof(path),"mod-%u.cubin",m->moduleId);
        FILE *file=fopen(path,"wb");
        if (!file || fwrite(m->pCubin,1,m->cubinSize,file)!=m->cubinSize) abort();
        fclose(file);
        return;
    }
    auto *cb=static_cast<const CUpti_CallbackData *>(data);
    if (cb->callbackSite!=CUPTI_API_ENTER || !cb->symbolName) return;
    if (id==CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx) {
        auto *cfg=static_cast<const cuLaunchKernelEx_params *>(cb->functionParams)->config;
        printf("grid %u %u %u threads %u smem %u %s\n",cfg->gridDimX,cfg->gridDimY,cfg->gridDimZ,
               cfg->blockDimX*cfg->blockDimY*cfg->blockDimZ,cfg->sharedMemBytes,cb->symbolName);
    } else {
        auto *p=static_cast<const cuLaunchKernel_params *>(cb->functionParams);
        printf("grid %u %u %u threads %u smem %u %s\n",p->gridDimX,p->gridDimY,p->gridDimZ,
               p->blockDimX*p->blockDimY*p->blockDimZ,p->sharedMemBytes,cb->symbolName);
    }
}
int main() {
    CUpti_SubscriberHandle handle;
    if (cuptiSubscribe(&handle,record,nullptr)!=CUPTI_SUCCESS ||
        cuptiEnableCallback(1,handle,CUPTI_CB_DOMAIN_RESOURCE,CUPTI_CBID_RESOURCE_MODULE_LOADED)!=CUPTI_SUCCESS ||
        cuptiEnableCallback(1,handle,CUPTI_CB_DOMAIN_DRIVER_API,CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx)!=CUPTI_SUCCESS ||
        cuptiEnableCallback(1,handle,CUPTI_CB_DOMAIN_DRIVER_API,CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel)!=CUPTI_SUCCESS) return 1;
    char msg[400]{};
    printf("cuBLAS %d\n",k26c_init(msg,sizeof msg));
    void *a,*b,*c;
    if (cudaMalloc(&a,96<<20) || cudaMalloc(&b,96<<20) || cudaMalloc(&c,384<<20)) return 2;
    int shapes[][5]={{512,512,512,0,2},{512,1024,512,0,2},{512,512,2048,0,1},
                     {128,512,32768,1,3},{128,1536,24576,1,5},{128,2048,7168,1,0},
                     {128,7168,4096,1,0},{2048,2048,2048,0,3},{2560,2560,2560,0,0},
                     {6144,6144,6144,0,0},{4096,2048,8192,0,0},{1024,1024,4096,0,2},
                     {4096,1536,24576,1,0}};
    for (auto &[m,k,n,nt,plan]:shapes) {
        printf("case %dx%dx%d/%d plan %d\n",m,k,n,nt,plan);
        void *h=k26c_open("lt",a,b,c,m,k,n,nt,msg,sizeof msg);
        if (!h || k26c_set_plan(h,plan)<0) return 3;
        k26c_launch(h);
        if (cudaDeviceSynchronize()) return 4;
        k26c_close(h);
    }
    cuptiUnsubscribe(handle);
    cudaFree(c); cudaFree(b); cudaFree(a);
}
