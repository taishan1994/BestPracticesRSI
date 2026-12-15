#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cmath>
using BF16 = __nv_bfloat16;
static void need(cudaError_t status,const char* where) {
 if(status!=cudaSuccess){fprintf(stderr,"%s: %s\n",where,cudaGetErrorString(status));exit(1);}
}
static void need(cublasStatus_t status,const char* where) {
 if(status!=CUBLAS_STATUS_SUCCESS){fprintf(stderr,"%s: %d\n",where,int(status));exit(1);}
}
int main() {
 constexpr int G=2, M=8, K=64, rows[2]={3,1}, problems=4;
 std::vector<BF16> weights(G*M*K), x(problems*K), y(problems*M);
 std::vector<float> target(problems*M);
 for(int g=0;g<G;++g) {
  for(int i=0;i<M*K;++i) weights[g*M*K+i]=__float2bfloat16((i%35-17)*0.01f+g*0.022f);
 }
 int offset=0;
 for(int g=0;g<G;++g) {
  for(int r=0;r<rows[g];++r) {
   const int index=offset+r;
   for(int k=0;k<K;++k)x[index*K+k]=__float2bfloat16((r+1)*0.2f-k*0.01f+g*0.1f);
   for(int m=0;m<M;++m) {
    float sum=0;
    for(int k=0;k<K;++k)sum += __bfloat162float(weights[g*M*K+m*K+k])*__bfloat162float(x[index*K+k]);
    target[index*M+m]=sum;
   }
  }
  offset += rows[g];
 }
 BF16* wa=(BF16*)0;BF16* xb=(BF16*)0;BF16* out=(BF16*)0;
 need(cudaMalloc((void**)&wa,weights.size()*2),"weight malloc"); 
 need(cudaMalloc((void**)&xb,x.size()*2),"x malloc");
 need(cudaMalloc((void**)&out,y.size()*2),"out malloc");
 need(cudaMemcpy(wa,weights.data(),weights.size()*2,cudaMemcpyHostToDevice),"weight copy");
 need(cudaMemcpy(xb,x.data(),x.size()*2,cudaMemcpyHostToDevice),"x copy");
 BF16* a_ptr[2]={wa,wa+M*K};
 BF16* b_ptr[2]={xb,xb+rows[0]*K};
 BF16* c_ptr[2]={out,out+rows[0]*M};
 void **da,**db,**dc;
 need(cudaMalloc((void**)&da,2*sizeof(void*)),"da pointers");
 need(cudaMalloc((void**)&db,2*sizeof(void*)),"db pointers");
 need(cudaMalloc((void**)&dc,2*sizeof(void*)),"dc pointers");
 need(cudaMemcpy(da,a_ptr,2*sizeof(void*),cudaMemcpyHostToDevice),"A pointers copy");
 need(cudaMemcpy(db,b_ptr,2*sizeof(void*),cudaMemcpyHostToDevice),"B pointers copy");
 need(cudaMemcpy(dc,c_ptr,2*sizeof(void*),cudaMemcpyHostToDevice),"C pointers copy");
 cublasHandle_t handle;
 need(cublasCreate(&handle),"blas handle");
 cublasOperation_t ta=CUBLAS_OP_T,tb=CUBLAS_OP_T;
 const int mArray[2]={M,M}, kArray[2]={K,K}, nArray[2]={rows[0],rows[1]};
 const int ldA=K,ldB=K,ldC=M,groups[2]={1,1};
 float alpha=1,beta=0;
 auto stat=cublasGemmGroupedBatchedEx(handle,&ta,&tb,mArray,nArray,kArray,&alpha,
   (const void*const*)da,CUDA_R_16BF,&ldA,(const void*const*)db,CUDA_R_16BF,&ldB,
   &beta,(void*const*)dc,CUDA_R_16BF,&ldC,G,groups,CUBLAS_COMPUTE_32F);
 need(stat,"grouped call");
 need(cudaDeviceSynchronize(),"sync");
 std::vector<BF16> actual(y.size());
 need(cudaMemcpy(actual.data(),out,y.size()*2,cudaMemcpyDeviceToHost),"read back");
 double max_error=0,sum_x=0;
 for(int i=0;i<target.size();++i) {
   double diff=std::abs(double(target[i])-double(__bfloat162float(actual[i])));
   max_error=std::max(max_error,diff);
   sum_x=std::max<double>(sum_x,std::abs(target[i]));
 }
 printf("GROUP_COUNT %d MAX_ERROR %.9f TARGET_ABSMAX %.9f\n",G,max_error,sum_x);
 printf("target %.9g vs cuBLAS %.9g\n",double(target[0]),double(__bfloat162float(actual[0])));
 return 0;
}
