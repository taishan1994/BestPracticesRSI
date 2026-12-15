#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
using BF16=__nv_bfloat16;
int main(){
 int N=1,M=4096,K=4096,gcount=8;
 void *a,*b,*c,**pa,**pb,**pc;
 cudaMalloc(&a,(size_t)gcount*M*K*2);cudaMalloc(&b,(size_t)gcount*N*K*2);cudaMalloc(&c,(size_t)gcount*M*N*2);cudaMalloc(&pa,(size_t)3*gcount*sizeof(void*));pb=pa+gcount;pc=pa+2*gcount;
 void* ptrs[24];for(int e=0;e<gcount;++e){ptrs[e]=(char*)a+(size_t)e*M*K*2;ptrs[gcount+e]=(char*)b+(size_t)e*K*2;ptrs[2*gcount+e]=(char*)c+(size_t)e*M*2;}cudaMemcpy(pa,ptrs,sizeof(ptrs),cudaMemcpyHostToDevice);
 std::vector<BF16> wh((size_t)gcount*M*K),xh(N*K),out((size_t)gcount*M*N);
 for(size_t i=0;i<wh.size();i++)wh[i]=__float2bfloat16(((i%127)-63)*.01f);
 for(int i=0;i<N*K;i++)xh[i]=__float2bfloat16((i%61-30)*.05f);
 cudaMemcpy(a,wh.data(),wh.size()*2,cudaMemcpyHostToDevice);cudaMemcpy(b,xh.data(),xh.size()*2,cudaMemcpyHostToDevice);
 cublasHandle_t h;cublasCreate(&h);cublasOperation_t ta=CUBLAS_OP_T,tb=CUBLAS_OP_N;float alpha=1,beta=0;
 auto status=cublasGemmGroupedBatchedEx(h,&ta,&tb,&M,&N,&K,&alpha,(const void*const*)pa,CUDA_R_16BF,&K,(const void*const*)pb,CUDA_R_16BF,&K,&beta,(void*const*)pc,CUDA_R_16BF,&M,gcount,&N,CUBLAS_COMPUTE_32F);
 cudaDeviceSynchronize();cudaMemcpy(out.data(),c,out.size()*2,cudaMemcpyDeviceToHost);
 float expected=0;for(int k=0;k<K;k++)expected+=__bfloat162float(wh[k])*__bfloat162float(xh[k]);
 printf("status %d out %.4f expected %.4f wh0 %.4f xh0 %.4f\n",status,__bfloat162float(out[0]),expected,__bfloat162float(wh[0]),__bfloat162float(xh[0]));
 cudaFree(a);cudaFree(b);cudaFree(c);cudaFree(pa);cudaDeviceReset();return 0;
}
