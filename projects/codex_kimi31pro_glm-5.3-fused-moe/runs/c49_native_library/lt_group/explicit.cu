#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
using BF16=__nv_bfloat16;
void chk(cublasStatus_t s,const char*op){if(s!=CUBLAS_STATUS_SUCCESS){printf("%s status %d\n",op,int(s));exit(2);}}
void chk(cudaError_t s,const char*op){if(s!=cudaSuccess){printf("%s %s\n",op,cudaGetErrorString(s));exit(3);}}
template<class T>T*dev(const T*p,size_t bytes){void*q;chk(cudaMalloc(&q,bytes),"alloc");chk(cudaMemcpy(q,p,bytes,cudaMemcpyHostToDevice),"copy");return (T*)q;}
void set(cublasLtMatrixLayout_t d,cublasLtMatrixLayoutAttribute_t a,const void*p,size_t bytes){chk(cublasLtMatrixLayoutSetAttribute(d,a,p,bytes),"attr");}
cublasLtMatrixLayout_t desc(int64_t rows,void*cols,void*ld){
 cublasLtMatrixLayout_t d;uint64_t r=rows;uint32_t batch=CUBLASLT_BATCH_MODE_GROUPED;
 chk(cublasLtMatrixLayoutCreate(&d,CUDA_R_16BF,rows,1,rows),"layout");
 cols=dev(cols,8);ld=dev(ld,8);
 set(d,CUBLASLT_GROUPED_MATRIX_LAYOUT_ROWS_ARRAY,&cols,8);
 set(d,CUBLASLT_MATRIX_LAYOUT_BATCH_MODE,&batch,4);
 set(d,CUBLASLT_GROUPED_MATRIX_LAYOUT_COLS_ARRAY,&cols,8);
 set(d,CUBLASLT_GROUPED_MATRIX_LAYOUT_LD_ARRAY,&ld,8);
 return d;
}
int main(int argc,char**argv){
 const int G=argc>1?atoi(argv[1]):2,K=64,N[2]={3,1},M=32;
 int64_t hrows[G]={K,K},hcols[G]={N[0],N[0]},hcolsB[G]={M,M},hld[G]={K,K};
 int64_t *rows=(int64_t*)dev<int64_t>(hrows,8*G),*cols=(int64_t*)dev<int64_t>(hcols,8*G);
 int64_t *colsB=(int64_t*)dev<int64_t>(hcolsB,8*G),*ld=(int64_t*)dev<int64_t>(hld,8*G);
 std::vector<BF16> aA(G*3*K),aB(G*M*K),result(G*3*M);
 for(int i=0;i<int(aA.size());i++)aA[i]=__float2bfloat16((i%31-15)*.03125f);
 for(int i=0;i<int(aB.size());i++)aB[i]=__float2bfloat16((i%43-21)*.015625f);
 auto a=(BF16*)dev(aA.data(),aA.size()*2),b=(BF16*)dev(aB.data(),aB.size()*2);
 std::vector<BF16*>ap{a,a+3*K},bp{b,b+M*K},dp(G);
 auto devA=(BF16**)dev(ap.data(),16),devB=(BF16**)dev(bp.data(),16);
 chk(cudaMalloc(&dp[0],3*M*2),"D0");chk(cudaMalloc(&dp[1],3*M*2),"D1");
 auto devD=(BF16**)dev(dp.data(),16);
 cublasLtHandle_t lt;chk(cublasLtCreate(&lt),"create");
 cublasLtMatrixLayout_t A=desc(K,cols,ld),B=desc(K,colsB,ld),D=desc(N[0],colsB,colsB);
 cublasLtMatmulDesc_t op;chk(cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F),"op");
 cublasLtMatmulPreference_t pr;chk(cublasLtMatmulPreferenceCreate(&pr),"pref");
 size_t wb=1<<20;chk(cublasLtMatmulPreferenceSetAttribute(pr,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&wb,8),"ws");
 cublasLtMatmulHeuristicResult_t al[16];int n=0;
 auto st=cublasLtMatmulAlgoGetHeuristic(lt,op,A,B,D,D,pr,8,al,&n);printf("EXPLICIT_GROUPED_G=%d status=%d num=%d\n",G,st,n);
 if(st)return 4;
 float alpha=1,beta=0;void*ws;chk(cudaMalloc(&ws,wb),"ws");
 chk(cublasLtMatmul(lt,op,&alpha,devA,A,devB,B,&beta,devD,D,devD,D,&al[0].algo,ws,wb,0),"matmul");
 chk(cudaDeviceSynchronize(),"sync");
 chk(cudaMemcpy(result.data(),dp[0],result.size()*2,cudaMemcpyDeviceToHost),"read");
 double error=0;for(int g=0;g<G;g++)for(int r=0;r<N[g];r++)for(int m=0;m<M;m++)for(int k=0;k<K;k++)error+=abs(__bfloat162float(result[(g*3+r)*M+m])-__bfloat162float(aA[g*3*K+r*K+k])*__bfloat162float(aB[g*M*K+m*K+k]));
 printf("NUMERIC %g\n",error);return error<1e-6?0:5;
}
