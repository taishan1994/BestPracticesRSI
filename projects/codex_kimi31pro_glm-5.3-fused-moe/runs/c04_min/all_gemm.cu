#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <vector>
#include <cstdio>
#include <cmath>
using BF16=__nv_bfloat16;
int main(int argc,char**argv){
 int M=argc>1?atoi(argv[1]):4096,N=argc>2?atoi(argv[2]):1,K=argc>3?atoi(argv[3]):4096;
 std::vector<BF16>A((size_t)M*K),B((size_t)N*K),C((size_t)M*N);
 for(size_t j=0;j<A.size();j++)A[j]=__float2bfloat16((j%197-98)*.001f);
 for(size_t j=0;j<B.size();j++)B[j]=__float2bfloat16((j%83-41)*.001f);
 BF16 *a,*b,*c,**da,**db,**dc;
 cudaMalloc((void**)&a,A.size()*2);cudaMalloc((void**)&b,B.size()*2);cudaMalloc((void**)&c,C.size()*2);cudaMalloc((void**)&da,8);cudaMalloc((void**)&db,8);cudaMalloc((void**)&dc,8);
 cudaMemcpy(a,A.data(),A.size()*2,cudaMemcpyHostToDevice);cudaMemcpy(b,B.data(),B.size()*2,cudaMemcpyHostToDevice);
 cudaMemcpy(da,&a,8,cudaMemcpyHostToDevice);cudaMemcpy(db,&b,8,cudaMemcpyHostToDevice);cudaMemcpy(dc,&c,8,cudaMemcpyHostToDevice);
 cublasHandle_t handle;cublasCreate(&handle);
 for(int ta=CUBLAS_OP_N;ta<=CUBLAS_OP_T;ta++)for(int tb=CUBLAS_OP_N;tb<=CUBLAS_OP_T;tb++){
  cublasOperation_t aa=(cublasOperation_t)ta,bb=(cublasOperation_t)tb;int gc=1,gs=1;
  cudaMemset(c,0,C.size()*2);float alpha=1,beta=0;
  auto st=cublasGemmGroupedBatchedEx(handle,&aa,&bb,&M,&N,&K,&alpha,(const void*const*)da,CUDA_R_16BF,&K,(const void*const*)db,CUDA_R_16BF,&K,&beta,(void*const*)dc,CUDA_R_16BF,&M,gc,&gs,CUBLAS_COMPUTE_32F);
  cudaDeviceSynchronize();
  std::vector<BF16>out(C.size());cudaMemcpy(out.data(),c,C.size()*2,cudaMemcpyDeviceToHost);
  double diff=0,refmean=0;for(int i=0;i<std::min(256,(int)M);i++){float expected=0;for(int q=0;q<K;q++)expected+=__bfloat162float(A[i*K+q])*__bfloat162float(B[q]);diff=std::max(diff,(double)std::abs(expected-__bfloat162float(out[i])));refmean+=std::abs(expected);}
  printf("shape M%d N%d K%d transA%d transB%d status%d err%.8f refmean%.2f out%.8g\n",M,N,K,ta,tb,int(st),diff,refmean/256,__bfloat162float(out[0]));
 }
 cudaDeviceReset();
}
