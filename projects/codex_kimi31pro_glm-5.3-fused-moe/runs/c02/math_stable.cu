#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <vector>
#include <cmath>
int main(){
const int N=16,K=128,M=96;
std::vector<float> a(N*K),b(M*K),c(M*N);for(int i=0;i<a.size();i++)a[i]=((i*51)%71-35)*.0031f;for(int i=0;i<b.size();i++)b[i]=((i*23)%61-30)*.0037f;
__nv_bfloat16*ad,*bd,*cd;cudaMalloc((void**)&ad,a.size()*2);cudaMalloc((void**)&bd,b.size()*2);cudaMalloc((void**)&cd,c.size()*2);
std::vector<__nv_bfloat16> av(a.size()),bv(b.size()),cv(c.size());
for(int i=0;i<a.size();i++){av[i]=__float2bfloat16(a[i]);a[i]=__bfloat162float(av[i]);}for(int i=0;i<b.size();i++){bv[i]=__float2bfloat16(b[i]);b[i]=__bfloat162float(bv[i]);}
cudaMemcpy(ad,av.data(),a.size()*2,cudaMemcpyHostToDevice);cudaMemcpy(bd,bv.data(),b.size()*2,cudaMemcpyHostToDevice);
void**as=cudaAllocateArray(&ad);void**bs=cudaAllocateArray(&bd);void**cs=cudaAllocateArray(&cd);/*unused,a.size()*2,cudaMemcpyHostToDevice);cudaMemcpy(bs,bv.data()*/,b.size()*2,cudaMemcpyHostToDevice);
cublasHandle_t h;cublasCreate(&h);cublasOperation_t tn=CUBLAS_OP_T,nn=CUBLAS_OP_N;float alpha=1,beta=0;int gc=1,gs=1;
auto status=cublasGemmGroupedBatchedEx(h,&tn,&nn,&M,&N,&K,&alpha,(const void*const*)as,CUDA_R_16BF,&K,(const void*const*)bs,CUDA_R_16BF,&K,&beta,(void*const*)cs,CUDA_R_16BF,&M,gc,&gs,CUBLAS_COMPUTE_32F);
cudaDeviceSynchronize();cudaMemcpy(cv.data(),cd,c.size()*2,cudaMemcpyDeviceToHost);
double diff=0;
for(int i=0;i<N;i++)for(int j=0;j<M;j++){double sum=0;for(int kk=0;kk<K;kk++)sum+=a[i*K+kk]*b[j*K+kk];diff=std::max(diff,std::abs(sum-__bfloat162float(cv[i*M+j])));}
printf("RowM layout op=T,N: status=%d diff=%g sum_output=%g\n",status,diff,__bfloat162float(cv[0]));
}
