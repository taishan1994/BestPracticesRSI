#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cstdio>
#define OK(x) do{auto s=x;if(s!=cudaSuccess){printf("cuda=%d %s line %d\n",s,cudaGetErrorString(s),__LINE__);return 1;}}while(0)
int main(){
 int groups=1,m=6,n=1,k=8,lda=k,ldb=k,ldc=m,count=1;
 OK(cudaDeviceSetLimit(cudaLimitPrintfFifoSize,1048576));
 __nv_bfloat16 *A[2],*B[2],*C[2];
 for(int i=0;i<2;i++){OK(cudaMalloc(&A[i],m*k*sizeof(A[0])));OK(cudaMalloc(&B[i],k*sizeof(B[0])));OK(cudaMalloc(&C[i],m*sizeof(C[0])));}
 __nv_bfloat16 **d_a,**d_b,**d_c;OK(cudaMalloc(&d_a,2*sizeof(void*)));OK(cudaMalloc(&d_b,2*sizeof(void*)));OK(cudaMalloc(&d_c,2*sizeof(void*)));
 OK(cudaMemcpy(d_a,A,16,cudaMemcpyHostToDevice));OK(cudaMemcpy(d_b,B,16,cudaMemcpyHostToDevice));OK(cudaMemcpy(d_c,C,16,cudaMemcpyHostToDevice));
 cublasHandle_t h;cublasCreate(&h);OK(cudaGetLastError());
 cublasOperation_t op=CUBLAS_OP_N;float alpha=1,beta=0;
 for(int i=0;i<1;i++){
  void* a=i==0?d_a:A;void* b=i==0?d_b:B;void* c=i==0?d_c:C;
  auto s=cublasGemmGroupedBatchedEx(h,&op,&op,&m,&n,&k,&alpha,(const void*const*)a,CUDA_R_16BF,&lda,(const void*const*)b,CUDA_R_16BF,&ldb,&beta,(void*const*)c,CUDA_R_16BF,&ldc,groups,&count,CUBLAS_COMPUTE_32F);
  printf("kind=%d status=%d\n",i,s);
  if(i==1){auto opaque=(const void*const*)A[0];auto opaqueb=(const void*const*)B[0];auto opaquet=(void*const*)C[0];s=cublasGemmGroupedBatchedEx(h,&op,&op,&m,&n,&k,&alpha,opaque,CUDA_R_16BF,&lda,opaqueb,CUDA_R_16BF,&ldb,&beta,opaquet,CUDA_R_16BF,&ldc,groups,&count,CUBLAS_COMPUTE_32F);printf("opaque status=%d\n",s);}
 }
 cublasDestroy(h);OK(cudaDeviceReset());return 0;
}
