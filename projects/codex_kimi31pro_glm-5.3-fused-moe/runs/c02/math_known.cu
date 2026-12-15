#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cmath>
#include <vector>
int main(){
 int nrows=1,ncols=4096,k=4096;auto fill=[](int n){std::vector<__nv_bfloat16>v(n);for(int i=0;i<n;i++)v[i]=__float2bfloat16((i%61-30)*.017f);return v;};
 auto w=fill(nrows*k), x=fill(ncols*k);std::vector<__nv_bfloat16> c(ncols);
 __nv_bfloat16 *wd,*xd,*cd;cudaMalloc((void**)&wd,w.size()*2);cudaMalloc((void**)&xd,x.size()*2);cudaMalloc((void**)&cd,c.size()*2);cudaMemcpy(wd,w.data(),w.size()*2,cudaMemcpyHostToDevice);cudaMemcpy(xd,x.data(),x.size()*2,cudaMemcpyHostToDevice);
 void*aps[][1]={{wd}};void*bps[][1]={{xd}};void*cps[][1]={{cd}};
 cublasHandle_t h;cublasCreate(&h);float alpha=1,beta=0;
 for(int caseid=0;caseid<4;caseid++){
 int M=(caseid/2)?k:ncols,N=(caseid/2)?ncols:nrows,K=k;
 int lda=(caseid/2)?ncols:k, ldb=(caseid/2)?k:ncols, ldc=(caseid/2)?1:ncols;
 cublasOperation_t tA=CUBLAS_OP_N,tB=(caseid%2)?CUBLAS_OP_T:CUBLAS_OP_N;
 auto status=cublasGemmEx(h,tA,tB,M,N,K,&alpha,(caseid/2)?xd:wd,CUDA_R_16BF,lda,(caseid/2)?wd:xd,CUDA_R_16BF,ldb,&beta,cd,CUDA_R_16BF,ldc,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT);
 cudaDeviceSynchronize();cudaMemcpy(c.data(),cd,ncols*2,cudaMemcpyDeviceToHost);
 double error=0;for(int i=0;i<ncols;i++){float z=0;for(int q=0;q<k;q++)z+=(double)__bfloat162float(x[i*k+q])*(double)__bfloat162float(w[q]);error=std::max(error,std::abs(z-__bfloat162float(c[i])));}
 printf("%d status=%d m=%d n=%d lda=%d ldb=%d ldc=%tiled%sn",caseid,status,M,N,lda,ldb,ldc,"err");
 }
}
