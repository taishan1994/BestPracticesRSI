#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <vector>
#include <cstdio>
#include <cmath>
#define CK(x) do{auto e=(x);if(e!=cudaSuccess){printf("cuda %s line %d\n",cudaGetErrorString(e),__LINE__);return 1;}}while(0)
using T=__nv_bfloat16;
int main(){
 int N=1,M=4096,K=4096,G=8;
 std::vector<float> ah(G*M*K),bh(G*N*K);
 for(int e=0;e<G;e++){
  for(int j=0;j<M*K;j++)ah[e*M*K+j]=(j%137)*.012345f;
  for(int j=0;j<K;j++)bh[e*K+j]=(j%71)*.002345f;
 }
 std::vector<T> wh(G*M*K),xh(G*K);
 for(int i=0;i<ah.size();i++)wh[i]=__float2bfloat16(ah[i]);
 for(int i=0;i<bh.size();i++)xh[i]=__float2bfloat16(bh[i]);
 void*device_wh=0,*device_xh=0,*device_out=0,**pa=0,**pb=0,**pc=0;
 CK(cudaMalloc((void**)&device_wh,wh.size()*2));CK(cudaMalloc((void**)&device_xh,xh.size()*2));CK(cudaMalloc((void**)&device_out,(size_t)G*N*M*2));
 CK(cudaMemcpy(device_wh,wh.data(),wh.size()*2,cudaMemcpyHostToDevice));CK(cudaMemcpy(device_xh,xh.data(),xh.size()*2,cudaMemcpyHostToDevice));
 CK(cudaMalloc((void**)&pa,3*G*sizeof(void*)));pb=pa+G;pc=pa+2*G;
 void*aval[G],*bval[G],*cval[G];
 for(int e=0;e<G;e++){aval[e]=(T*)device_wh+(size_t)e*M*K;bval[e]=(T*)device_xh+(size_t)e*K;cval[e]=(T*)device_out+(size_t)e*M;}
 CK(cudaMemcpy(pa,aval,G*8,cudaMemcpyHostToDevice));CK(cudaMemcpy(pb,bval,G*8,cudaMemcpyHostToDevice));CK(cudaMemcpy(pc,cval,G*8,cudaMemcpyHostToDevice));
 cublasOperation_t ta=CUBLAS_OP_T,tb=CUBLAS_OP_N;int lda=K,ldb=K;float alpha=1,beta=0;
 cublasHandle_t handle;cublasCreate(&handle);
 int group=G,gs=1;
 auto status=cublasGemmGroupedBatchedEx(handle,&ta,&tb,&M,&N,&K,&alpha,(const void*const*)pa,CUDA_R_16BF,&lda,(const void*const*)pb,CUDA_R_16BF,&ldb,&beta,(void*const*)pc,CUDA_R_16BF,&M,G,&gs,CUBLAS_COMPUTE_32F);
 CK(cudaDeviceSynchronize());printf("status=%d\n",int(status));
 std::vector<double> output((size_t)G*M);std::vector<T> tmp((size_t)G*M);CK(cudaMemcpy(tmp.data(),device_out,tmp.size()*2,cudaMemcpyDeviceToHost));
 for(size_t i=0;i<(size_t)G*M;i++)output[i]=__bfloat162float(tmp[i]);
 double mx=0,r=0;for(int e=0;e<G;e++)for(int dot=0;dot<256;dot++){double expected=0;for(int j=0;j<K;j++)expected+=(double)ah[e*M*K+dot*K+j]*bh[e*K+j];mx=std::max(mx,std::abs(expected-output[e*M+dot]));r+=std::abs(expected);}
 printf("maxdiff=%g meanref=%g out=%g\n",mx,r/(G*256),output[0]);
 CK(cudaDeviceReset());return 0;
}
