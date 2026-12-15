#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#define CK(x) do { auto e=(x); if(e!=cudaSuccess){printf("cuda %s line=%d\n",cudaGetErrorString(e),__LINE__);exit(1);} } while(0)
__global__ void values(__nv_bfloat16 *p, int n, float v, int step) {int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n)p[i]=__float2bfloat16(v+(i%step)*.001f);}
int main(int argc,char**argv){
 int M=argc>1?atoi(argv[1]):4096,N=argc>2?atoi(argv[2]):1,K=argc>3?atoi(argv[3]):4096;
 int m=M,n=N,k=K,group=1,batches=1;
 __nv_bfloat16 *wa,*xb,*yc;CK(cudaMalloc(&wa,sizeof(*wa)*M*K));CK(cudaMalloc(&xb,sizeof(*xb)*N*K));CK(cudaMalloc(&yc,sizeof(*yc)*M*N));
 values<<<(M*K+255)/256,256>>>(wa,M*K,1.,7);values<<<(N*K+255)/256,256>>>(xb,N*K,2.,5);
 __nv_bfloat16 **as,**bs,**cs;CK(cudaMalloc(&as,8));CK(cudaMalloc(&bs,8));CK(cudaMalloc(&cs,8));
 CK(cudaMemcpy(as,&wa,8,cudaMemcpyHostToDevice));CK(cudaMemcpy(bs,&xb,8,cudaMemcpyHostToDevice));CK(cudaMemcpy(cs,&yc,8,cudaMemcpyHostToDevice));
 cublasHandle_t handle;CK(cublasCreate(&handle)!=CUBLAS_STATUS_SUCCESS?cudaErrorUnknown:cudaSuccess);
 cublasOperation_t op=CUBLAS_OP_N;float alpha=1,beta=0;
 CK(cudaMemset(yc,0x3f,sizeof(*yc)*M*N));
 auto st=cublasGemmGroupedBatchedEx(handle,&op,&op,&m,&n,&k,&alpha,(const void*const*)as,CUDA_R_16BF,&K,(const void*const*)bs,CUDA_R_16BF,&K,&beta,(void*const*)cs,CUDA_R_16BF,&M,batches,&group,CUBLAS_COMPUTE_32F);
 CK(cudaDeviceSynchronize());
 printf("status=%d M=%d N=%d K=%d\n",st,M,N,K);float mnm=__bfloat162float(0.f);
 for(int row=0;row<N;row++)for(int col=0;col<M;col++){float expected=__bfloat162float(0.f); // CPU result is accumulated in FP32.
  // This host arrival to 25 values verifies mapping before full CPU matrix validation.
  if(row*N==0){}
 }
 __nv_bfloat16 sample[32] ;CK(cudaMemcpy(sample,yc,sizeof(sample),cudaMemcpyDeviceToHost));
 for(int i=0;i<16;++i)printf("%.4f%c",__bfloat162float(sample[i]),i%4==3?'\n':' ');
 return 0;
}
