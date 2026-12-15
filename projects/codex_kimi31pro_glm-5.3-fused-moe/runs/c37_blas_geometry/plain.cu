#include <cublas_v2.h>
#include <cstdio>

int main(){
 const int T=1,N=4,K=4;
 float a[4]={1,2,3,4};
 float b[16]={};
 for(int i=0;i<4;i++)b[i*(i+1)]=1;
 float *da,*db,*dc;
 cudaMalloc(&da,16);cudaMalloc(&db,64);cudaMalloc(&dc,16);
 cudaMemcpy(da,a,16,cudaMemcpyHostToDevice);cudaMemcpy(db,b,64,cudaMemcpyHostToDevice);
 cublasHandle_t h;cublasCreate(&h);
 for(int mode: {CUBLAS_OP_N,CUBLAS_OP_T}){
  float alpha=1,beta=0;
  auto status=cublasGemmEx(h,CUBLAS_OP_N,mode,T,N,K,&alpha,da,CUDA_R_32F,K,db,CUDA_R_32F,K,&beta,dc,CUDA_16BF,T,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT);
  printf("Bmode=%d status=%d alpha_addr= %p\n",mode,status,&alpha);
  cudaDeviceSynchronize();
  float out[4];cudaMemcpy(out,db,16,cudaMemcpyDeviceToDevice);
  cudaMemcpy(out,dc,16,cudaMemcpyDeviceToHost);
  printf("COL_VECTOR: %g %g  %g %g\n",out[0],out[1],out[2],out[3]);
 }
}
