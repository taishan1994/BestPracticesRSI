#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cstdio>
int main(){
 const int M=6,N=1,K=8,groups=1,group_size=1;
 __nv_bfloat16 a[M*K],bb[K],c[M];float h[M*K],x[K];
 for(int i=0;i<M*K;i++){a[i]=__float2bfloat16((i%13-4)*.125f);h[i]=__bfloat162float(a[i]);}
 for(int i=0;i<K;i++){bb[i]=__float2bfloat16((i%5-1)*.25f);x[i]=__bfloat162float(bb[i]);}
__nv_bfloat16 *A,*B,*C,**pA,**pB,**pC;cudaMalloc(&A,sizeof(a));cudaMalloc(&B,sizeof(bb));cudaMalloc(&C,sizeof(c));cudaMalloc(&pA,8);cudaMalloc(&pB,8);cudaMalloc(&pC,8);
cudaMemcpy(A,a,sizeof(a),cudaMemcpyHostToDevice);cudaMemcpy(B,bb,sizeof(bb),cudaMemcpyHostToDevice);cudaMemcpy(pA,&A,8,cudaMemcpyHostToDevice);cudaMemcpy(pB,&B,8,cudaMemcpyHostToDevice);cudaMemcpy(pC,&C,8,cudaMemcpyHostToDevice);
cublasHandle_t handle;cublasCreate(&handle);float alpha=1,beta=0;
 for(int i=0;i<M;i++){float y=x[i];}
 cudaMemset(C,0,sizeof(c));
 cublasOperation_t a_op=CUBLAS_OP_T,b_op=CUBLAS_OP_N;
 auto s=cublasGemmGroupedBatchedEx(handle,&a_op,&b_op,&K,&N,&M,&alpha,
   (const void*const*)pB,CUDA_R_16BF,&K,(const void*const*)pA,CUDA_R_16BF,&K,&beta,
   (void*const*)pC,CUDA_R_16BF,&K,groups,&group_size,CUBLAS_COMPUTE_32F);
 cudaMemcpy(c,C,sizeof(c),cudaMemcpyDeviceToHost);
 printf("REVERSE_RESULT s=%d\n",s);
 for(int i=0;i<M;i++){float sum=0;for(int k=0;k<K;k++)sum+=h[i*K+k]*x[k];printf(" %f %f\n",sum,__bfloat162float(c[i]));}
}
