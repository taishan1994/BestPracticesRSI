#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cmath>
using T=__nv_bfloat16;
int main(int argc,char**argv){
 int m=argc>1?atoi(argv[1]):256,k=argc>2?atoi(argv[2]):4096;
 std::vector<T>W((size_t)m*k),X(k),Y(m);
 for(int i=0;i<W.size();i++)W[i]=__float2bfloat16(((i*13)%197-98)*.005f);
 for(int i=0;i<k;i++)X[i]=__float2bfloat16(((i*7)%73-36)*.005f);
 T*w,*x,*y;cudaMalloc((void**)&w,W.size()*2);cudaMalloc((void**)&x,k*2);cudaMalloc((void**)&y,m*2);cudaMemcpy(w,W.data(),W.size()*2,cudaMemcpyHostToDevice);cudaMemcpy(x,X.data(),k*2,cudaMemcpyHostToDevice);
 cublasHandle_t h;cublasCreate(&h);float alpha=1,beta=0;
 for(auto op : {CUBLAS_OP_N,CUBLAS_OP_T}){
  cudaMemset(y,0,m*2);
  auto st=cublasGemmEx(h,op,CUBLAS_OP_N,m,1,k,&alpha,w,CUDA_R_16BF,k,x,CUDA_R_16BF,k,&beta,y,CUDA_R_16BF,m,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT);
  cudaDeviceSynchronize();std::vector<T>out(m);cudaMemcpy(out.data(),y,m*2,cudaMemcpyDeviceToHost);
  double maxdiff=0,refmean=0,actmean=0;
  for(int i=0;i<m;i++){float ref=0;for(int j=0;j<k;j++)ref+=__bfloat162float(W[i*k+j])*__bfloat162float(X[j]);maxdiff=std::max(maxdiff,(double)std::abs(ref-__bfloat162float(out[i])));refmean+=std::abs(ref);actmean+=std::abs(__bfloat162float(out[i]));}
  printf("M%d K%d op%d status%d diff%.8g refmean%.8g actualmean%.8g out%.8g\n",m,k,op,int(st),maxdiff,refmean/m,actmean/m,__bfloat162float(out[0]));
 }
 return 0;
}
