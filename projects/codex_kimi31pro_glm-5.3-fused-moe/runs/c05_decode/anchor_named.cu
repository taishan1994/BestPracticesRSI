#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
__global__ void fill_f16(__nv_bfloat16*p,int64_t total,int rowsize,int period){
 int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;
 if(i<total)p[i]=__float2bfloat16((i%period)*.0021f);
}
int main(int argc,char**argv) {
  int N=argc>1?atoi(argv[1]):1,M=512,K=4096;
  __nv_bfloat16 *a,*b,*c;
  cudaMalloc((void**)&a,(size_t)M*K*2);cudaMalloc((void**)&b,(size_t)N*K*2);cudaMalloc((void**)&c,(size_t)N*M*2);
  fill_f16<<<(M*K+255)/256,256>>>(a,(int64_t)M*K,K,509);
  fill_f16<<<(N*K+255)/256,256>>>(b,(size_t)N*K,K,257);
  fill_f16<<<(N*M+255)/256,256>>>(c,(size_t)N*M,M,7);
  void**ptrs;
  cudaMalloc((void**)&ptrs,24);
  void*aval[3]={a,b,c};cudaMemcpy(ptrs,aval,24,cudaMemcpyHostToDevice);
  __nv_bfloat16**aa=(__nv_bfloat16**)ptrs,**bb=aa+1,**cc=aa+2;
  cublasHandle_t handle;cublasCreate(&handle);float alpha=1,beta=0;
  int lda=K,ldb=K,ldc=M,gcount=1;
  cublasOperation_t opa=CUBLAS_OP_T,opb=CUBLAS_OP_N;
  auto st=cublasGemmGroupedBatchedEx(handle,&opa,&opb,&M,&N,&K,&alpha,(const void*const*)aa,CUDA_R_16BF,&lda,(const void*const*)bb,CUDA_R_16BF,&ldb,&beta,(void*const*)cc,CUDA_R_16BF,&ldc,1,&gcount,CUBLAS_COMPUTE_32F);
  auto er=cudaDeviceSynchronize();printf("N%d M%d K%d ST%d CUDA%s\n",N,M,K,st,cudaGetErrorString(er));
  __nv_bfloat16 out[1];
  cudaMemcpy(out,c,2,cudaMemcpyDeviceToHost);printf("out %.6f\n",__bfloat162float(out[0]));
  __nv_bfloat16 ref[4096];cudaMemcpy(ref,b,K*2,cudaMemcpyDeviceToHost);
  double sum=0;for(int j=0;j<K;j++)sum+=(double)__bfloat162float(b[j]);
  printf("pattern %g\n",sum);
  return int(st);
}
