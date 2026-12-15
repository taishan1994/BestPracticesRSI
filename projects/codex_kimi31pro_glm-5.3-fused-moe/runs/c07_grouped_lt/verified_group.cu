#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <vector>
#include <cmath>
int main(){
 const int G=8,M=4096,N=1,K=4096; // eight same-dimension problems.
 std::vector<__nv_bfloat16> a(G*M*K),b(G*K),y(G*M);
 for(size_t i=0;i<a.size();i++)a[i]=__float2bfloat16((i%127-63)*.01f);
 for(int i=0;i<G*K;i++)b[i]=__float2bfloat16((i%61-30)*.05f);
 __nv_bfloat16 *da,*db,*dy;cudaMalloc(&da,a.size()*2);cudaMalloc(&db,b.size()*2);cudaMalloc(&dy,y.size()*2);
 cudaMemcpy(da,a.data(),a.size()*2,cudaMemcpyHostToDevice);cudaMemcpy(db,b.data(),b.size()*2,cudaMemcpyHostToDevice);
 __nv_bfloat16 **pa,**pb,**py;cudaMalloc(&pa,G*3*sizeof(void*));pb=pa+G;py=pa+2*G;
 std::vector<void*> A(G),B(G),Y(G);
 for(int e=0;e<G;e++){A[e]=da+(size_t)e*M*K;B[e]=db+e*K;Y[e]=dy+e*M;}
 cudaMemcpy(pa,A.data(),G*8,cudaMemcpyHostToDevice);cudaMemcpy(pb,B.data(),G*8,cudaMemcpyHostToDevice);cudaMemcpy(py,Y.data(),G*8,cudaMemcpyHostToDevice);
 cublasHandle_t h;cublasCreate(&h);
 cublasOperation_t ta=CUBLAS_OP_T,tb=CUBLAS_OP_N;float alpha=1,beta=0;int groups=1,z=G;
 auto st=cublasGemmGroupedBatchedEx(h,&ta,&tb,&M,&N,&K,&alpha,(const void*const*)pa,CUDA_R_16BF,&K,(const void*const*)pb,CUDA_R_16BF,&K,&beta,(void*const*)py,CUDA_R_16BF,&M,groups,&z,CUBLAS_COMPUTE_32F);
 printf("CALL_STATUS=%d\n",int(st));
 cudaDeviceSynchronize();
 std::vector<__nv_bfloat16> out(y.size());cudaMemcpy(out.data(),dy,y.size()*2,cudaMemcpyDeviceToHost);
 float diff=0,expected0=0;
 for(int e=0;e<G;e++)for(int j=0;j<M;j++){double ref=0;for(int k=0;k<K;k++)ref+=(double)__bfloat162float(a[e*M*K+j*K+k])*__bfloat162float(b[e*K+k]);diff=std::max(diff,(float)std::abs(ref-__bfloat162float(out[e*M+j])));if(e==0&&j==0)expected0=ref;}
 printf("EXPECTED_0=%g GOT_0=%g MAXERR=%g\n",expected0,__bfloat162float(out[0]),diff);
}
