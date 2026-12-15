#include <cublas_v2.h>
#include <cstdio>
int main(){
 const int T=1,N=4,K=4;
 float a[4]={1,2,3,4};
 float b[16] = {};
 for(int i=0;i<K;i++)b[i*(i+1)]=1.f;
 float *da,*db,*dc;
 cudaMalloc(&da,16);cudaMalloc(&db,64);cudaMalloc(&dc,16);
 cudaMemcpy(da,a,16,cudaMemcpyHostToDevice);
 cudaMemcpy(db,b,64,cudaMemcpyHostToDevice);
 cublasHandle_t h;cublasCreate(&h);
 float alpha=1.f,beta=0.f;
 for(auto mode: {CUBLAS_OP_N,CUBLAS_OP_T}){
 auto st = cublasGemmEx(h,CUBLAS_OP_N,mode,T,N,K,&alpha,da,CUDA_R_32F,K,db,CUDA_R_32F,K,&beta,dc,CUDA_R_32F,T,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT);
  cudaError_t er=cudaDeviceSynchronize();
  float out[4];cudaMemcpy(out,dc,16,cudaMemcpyDeviceToHost);
  printf("Bmode=%d status=%d cuda=%d y: %g %g %g %g\n",mode,st,er,out[0],out[1],out[2],out[3]);
 }
 cudaMemset(dc,0,16);
 auto st=cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,N,T,K,&alpha,db,CUDA_R_32F,K,da,CUDA_R_32F,K,&beta,dc,CUDA_R_32F,N,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT);
 cudaError_t er=cudaDeviceSynchronize();
 float out[4];cudaMemcpy(out,dc,16,cudaMemcpyDeviceToHost);
 printf("oldstatus=%d cuda=%d y: %g %g %g %g\n",st,er,out[0],out[1],out[2],out[3]);
 return 0;
}
