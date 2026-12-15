#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
int main(){int m=2048,n=1,k=4096,gc=1,gs=1;size_t asz=(size_t)m*k, bsz=(size_t)n*k;
 void*a,*b,*c;cudaMalloc(&a,asz*2);cudaMalloc(&b,bsz*2);cudaMalloc(&c,m*n*2);
 std::vector<__nv_bfloat16> ah(asz),bh(bsz),ch(m*n);
 for(size_t i=0;i<asz;i++)ah[i]=__float2bfloat16(((i*13)%197-98)*.012345f);
 for(size_t i=0;i<bsz;i++)bh[i]=__float2bfloat16(((i*17)%83-41)*.023456f);
 cudaMemcpy(a,ah.data(),asz*2,cudaMemcpyHostToDevice);cudaMemcpy(b,bh.data(),bsz*2,cudaMemcpyHostToDevice);
 void*as[]={a};void*bs[]={b};void*cs[]={c};
 void**pa,**pb,**pc;cudaMalloc(&pa,8);cudaMalloc(&pb,8);cudaMalloc(&pc,8);
 cudaMemcpy(pa,as,8,cudaMemcpyHostToDevice);cudaMemcpy(pb,bs,8,cudaMemcpyHostToDevice);cudaMemcpy(pc,cs,8,cudaMemcpyHostToDevice);
 cublasHandle_t handle;cublasCreate(&handle);float alpha=1,beta=0; cublasOperation_t op;
 for(int ii=0;ii<3;ii++){op=ii==1?CUBLAS_OP_T:CUBLAS_OP_N;int mout=ii==2?1:m;
  auto result=cublasGemmGroupedBatchedEx(handle,&op,&op,&mout,&n,&k,&alpha,(const void*const*)pa,CUDA_R_16BF,&k,(const void*const*)pb,CUDA_R_16BF,&k,&beta,(void*const*)pc,CUDA_R_16BF,&mout,1,&gs,CUBLAS_COMPUTE_32F);
  cudaDeviceSynchronize();cudaMemcpy(ch.data(),c,ch.size()*2,cudaMemcpyDeviceToHost);
  double maxabs=0,diff=0;
  for(int col=0;col<m;col++){double ref=0;for(int j=0;j<k;j++)ref+=(double)__bfloat162float(ah[col*k+j])*(double)__bfloat162float(bh[j]);diff=fmax(diff,fabs(ref-__bfloat162float(ch[col])));maxabs=fmax(maxabs,fabs(ref));}
  printf("case=%d status=%d diff=%g expectedmean=%g\n",ii,result,diff,maxabs);
 }
}
