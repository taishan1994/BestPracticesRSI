#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <vector>
#include <cmath>
int main(){
 const int N=16,K=128,M=96;int gc=1,gs=1;
 std::vector<float> a(N*K),b(M*K),c(M*N);
 for(int i=0;i<N*K;i++)a[i]=1.0f;
 for(int i=0;i<M*K;i++)b[i]=(i%K)*0.03125f+(i/K)*0.125f;
 std::vector<__nv_bfloat16> av(N*K),bv(M*K),cv(M*N);
 for(int i=0;i<N*K;i++)av[i]=__float2bfloat16(a[i]);
 for(int i=0;i<M*K;i++)bv[i]=__float2bfloat16(b[i]);
 for(int i=0;i<N*K;i++)a[i]=__bfloat162float(av[i]);
 for(int i=0;i<M*K;i++)b[i]=__bfloat162float(bv[i]);
 void*ad;void*bd;void*cd;void**pa;void**pb;void**pc;
 cudaMalloc(&ad,N*K*2);cudaMalloc(&bd,M*K*2);cudaMalloc(&cd,M*N*2);cudaMalloc(&pa,8);cudaMalloc(&pb,8);cudaMalloc(&pc,8);
 cudaMemcpy(ad,av.data(),N*K*2,cudaMemcpyHostToDevice);cudaMemcpy(bd,bv.data(),M*K*2,cudaMemcpyHostToDevice);
 cudaMemcpy(pa,&ad,8,cudaMemcpyHostToDevice);cudaMemcpy(pb,&bd,8,cudaMemcpyHostToDevice);cudaMemcpy(pc,&cd,8,cudaMemcpyHostToDevice);
 cublasHandle_t h;cublasCreate(&h);cublasSetMathMode(h,CUBLAS_DEFAULT_MATH);
 int m=K,n=N,k=M; float alpha=1,beta=0; cublasOperation_t aa=CUBLAS_OP_N,bb=CUBLAS_OP_N;float alpha=1,beta=0;
 auto status=cublasGemmGroupedBatchedEx(h,&aa,&bb,&M,&N,&K,&alpha,(const void*const*)pa,CUDA_R_16BF,&K,(const void*const*)pb,CUDA_R_16BF,&K,&beta,(void*const*)pc,CUDA_R_16BF,&M,1,&gs,CUBLAS_COMPUTE_32F);
 cudaDeviceSynchronize();cudaMemcpy(cv.data(),cd,M*N*2,cudaMemcpyDeviceToHost);
 double error=0;for(int i=0;i<N;i++)for(int j=0;j<M;j++){double sum=0;for(int q=0;q<K;q++)sum+=(double)a[i*K+q]*b[j*K+q];error=std::max(error,std::abs(sum-__bfloat162float(cv[i*M+j])));}
 printf("TN status=%d error=%g\n",status,error);printf("actual:");for(int i=0;i<16;i++)printf("%g ",__bfloat162float(cv[i]));printf("\nexpected:");for(int i=0;i<16;i++)printf("%g ",K*(i%M)*.125);printf("\n");
 return 0;
}
