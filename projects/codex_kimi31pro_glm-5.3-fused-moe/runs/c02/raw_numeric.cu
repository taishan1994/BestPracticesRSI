#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
int main(){
 int N=16,K=4096,M=2048;std::vector<float>ah(N*K),bh(K*M),ch(M*N);
 for(int i=0;i<ah.size();i++)ah[i]=((i*51)%71-35)*.0031f;
 for(int i=0;i<bh.size();i++)bh[i]=((i*23)%61-30)*.0037f;
 __nv_bfloat16*a,*b,*c,**pa,**pb,**pc;
 cudaMalloc((void**)&a,ah.size()*2);cudaMalloc((void**)&b,bh.size()*2);cudaMalloc((void**)&c,ch.size()*2);
 cudaMalloc((void**)&pa,8);cudaMalloc((void**)&pb,8);cudaMalloc((void**)&pc,8);
 std::vector<__nv_bfloat16>as(ah.size()),bs(bh.size()),cs(ch.size());
 for(int i=0;i<ah.size();i++)as[i]=__float2bfloat16(ah[i]);
 for(int i=0;i<bh.size();i++)bs[i]=__float2bfloat16(bh[i]);
 cudaMemcpy(a,as.data(),as.size()*2,cudaMemcpyHostToDevice);cudaMemcpy(b,bs.data(),bs.size()*2,cudaMemcpyHostToDevice);
 cudaMemcpy(pa,&a,8,cudaMemcpyHostToDevice);cudaMemcpy(pb,&b,8,cudaMemcpyHostToDevice);cudaMemcpy(pc,&c,8,cudaMemcpyHostToDevice);
 cublasHandle_t h;cublasCreate(&h);cublasOperation_t transa=CUBLAS_OP_N,transb=CUBLAS_OP_T;float alpha=1,beta=0;
 auto s=cublasGemmGroupedBatchedEx(h,&transa,&transb,&N,&M,&K,&alpha,(const void*const*)&a,CUDA_R_16BF,&K,(const void*const*)pb,CUDA_R_16BF,&K,&beta,(void*const*)pc,CUDA_R_16BF,&N,1,&N,CUBLAS_COMPUTE_32F);
 printf("status N host_ptr %d\n",s);cudaDeviceSynchronize();cudaMemcpy(cs.data(),c,ch.size()*2,cudaMemcpyDeviceToHost);
 double diff=0;for(int row=0;row<M;row++)for(int j=0;j<N;j++){float sum=0;for(int i=0;i<K;i++)sum+=(double)ah[j*K+i]*bh[row*K+i];double d=sum-__bfloat162float(cs[j+row*N]);diff=fmax(diff,fabs(d));}
printf("column-major N host diff %g\n",diff);
}
