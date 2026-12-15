#include <cublasLt.h>
#include <cuda_bf16.h>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <algorithm>
static void blas(cublasStatus_t s,const char*where){if(s!=CUBLAS_STATUS_SUCCESS){std::fprintf(stderr,"%s error %d\n",where,int(s));exit(1);}}
static void cuda_ok(cudaError_t s,const char*where){if(s!=cudaSuccess){std::fprintf(stderr,"%s: %s\n",where,cudaGetErrorString(s));exit(1);}}
static void*dev(const void*source,size_t bytes){void*p;cuda_ok(cudaMalloc(&p,bytes),"alloc");cuda_ok(cudaMemcpy(p,source,bytes,cudaMemcpyHostToDevice),"copy");return p;}
static void attr(cublasLtHandle_t h,cublasLtMatrixLayout_t d,cublasLtMatrixLayoutAttribute_t a,const void*p,size_t size){blas(cublasLtMatrixLayoutSetAttribute(d,a,p,size),"set layout");}
int main(){
 int groups=2,K=64,N[]={3,1},M=32;
 cublasLtHandle_t lt;blas(cublasLtCreate(&lt),"lt");
 size_t ver=cublasLtGetCudartVersion();
 int major=0,minor=0,rev=0;
 auto ma=cublasLtGetProperty(MAJOR_VERSION,&major);
 auto mi=cublasLtGetProperty(MINOR_VERSION,&minor);
 auto rp=cublasLtGetProperty(PATCH_LEVEL,&rev);
 printf("VERSION %d %d %d status %d %d %d cudart %zu\n",major,minor,rev,ma,mi,rp,ver);
 cublasLtMatrixLayout_t a,b,c;
 auto st1=cublasLtMatrixLayoutCreate(&a,CUDA_R_16BF,64,3,64);
 auto st2=cublasLtMatrixLayoutCreate(&b,CUDA_R_16BF,64,32,64);
 auto st3=cublasLtMatrixLayoutCreate(&c,CUDA_R_16BF,64,64,64);
 for(auto d:{a,b,c}){
  uint32_t order= CUBLASLT_ORDER_ROW;
  blas(cublasLtMatrixLayoutSetAttribute(d,CUBLASLT_MATRIX_LAYOUT_ORDER,&order,4),"set layout");
 }
 cublasLtMatmulDesc_t op;blas(cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F),"desc");
 cublasLtMatmulPreference_t pref;blas(cublasLtMatmulPreferenceCreate(&pref),"pref");
 size_t wb=1<<20;blas(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&wb,8),"wb");
 cublasLtMatmulHeuristicResult_t results[3];int n=0;
 auto hs=cublasLtMatmulAlgoGetHeuristic(lt,op,a,b,c,c,pref,3,results,&n);
 printf("ROUTING_LT_BASE supported %d %d %d %d algos %d\n",st1,st2,st3,hs,n);
 for(int i=0;i<n;i++){int one=-1;size_t got=0;
  auto status=cublasLtMatmulAlgoCapGetAttribute(&results[i].algo,CUBLASLT_ALGO_CAP_POINTER_ARRAY_GROUPED_SUPPORT,&one,4,&got);
  int id=-1;cublasLtMatmulAlgoConfigGetAttribute(&results[i].algo,CUBLASLT_ALGO_CONFIG_ID,&id,4,&got);
  printf("ALGO %d id %d grouped %d capStatus %d\n",i,id,one,status);
 }
 if((int)hs!=CUBLAS_STATUS_SUCCESS||n==0) return 1;
}
