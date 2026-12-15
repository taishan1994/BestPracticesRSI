#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <vector>
int main(){
 int b=2,m=6,n=1,k=8;std::vector<__nv_bfloat16> ah(b*m*k),bh(b*k),ch(b*m);
 for(int i=0;i<ah.size();i++)ah[i]=__float2bfloat16((i%17-8)*.125f);
 for(int i=0;i<bh.size();i++)bh[i]=__float2bfloat16((i%7-3)*.25f);
 __nv_bfloat16 *a,*bb,*c,*a0,*b0,*c0;cudaMalloc(&a,ah.size()*2);cudaMalloc(&bb,bh.size()*2);cudaMalloc(&c,ch.size()*2);
 cudaMemcpy(a,ah.data(),ah.size()*2,cudaMemcpyHostToDevice);cudaMemcpy(bb,bh.data(),bh.size()*2,cudaMemcpyHostToDevice);
 
 std::vector<void*>ap={a,a+m*k};std::vector<void*>bp={bb,bb+k};std::vector<void*>cp={c,c+m};
 __nv_bfloat16 **da,**db,**dc;cudaMalloc(&da,16);cudaMalloc(&db,16);cudaMalloc(&dc,16);
 cudaMemcpy(da,ap.data(),16,cudaMemcpyHostToDevice);cudaMemcpy(db,bp.data(),16,cudaMemcpyHostToDevice);cudaMemcpy(dc,cp.data(),16,cudaMemcpyHostToDevice);
 cublasOperation_t op=CUBLAS_OP_N;float alpha=1,beta=0;
 cublasHandle_t handle;cublasCreate(&handle);
 for(int groups=1;groups<=2;++groups){
  auto status=cublasGemmGroupedBatchedEx(handle,&op,&op,&m,&n,&k,&alpha,(const void*const*)da,CUDA_R_16BF,&k,(const void*const*)db,CUDA_R_16BF,&k,&beta,(void*const*)dc,CUDA_R_16BF,&m,groups,&n,CUBLAS_COMPUTE_32F);
  printf("groups=%d status=%d\n",groups,status);
  cudaMemset(c,0,ch.size()*2);
  status=cublasGemmGroupedBatchedEx(handle,&op,&op,&m,&n,&k,&alpha,(const void*const*)da,CUDA_R_16BF,&k,(const void*const*)db,CUDA_R_16BF,&k,&beta,(void*const*)dc,CUDA_R_16BF,&k,&count,CUBLAS_COMPUTE_32F);
 }
 std::vector<__nv_bfloat16> output(ch.size());cudaMemcpy(output.data(),c,ch.size()*2,cudaMemcpyDeviceToHost);
 for(int i=0;i<b;++i){for(int j=0;j<m;++j){float sum=0;for(int q=0;q<k;++q)sum+=__bfloat162float(ah[i*m*k+j*k+q])*__bfloat162float(bh[i*k+q]);printf(" %f %f\n",sum,__bfloat162float(output[i*m+j]));}}
}
