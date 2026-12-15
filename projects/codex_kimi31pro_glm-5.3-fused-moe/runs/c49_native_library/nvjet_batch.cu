#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <limits>
using BF16=__nv_bfloat16;
void ck(cublasStatus_t s,const char* w){if(s!=CUBLAS_STATUS_SUCCESS){printf("FAIL %s status=%d\n",w,s);exit(2);}}
void ck(cudaError_t s,const char*w){if(s!=cudaSuccess){printf("FAIL %s %s\n",w,cudaGetErrorString(s));exit(3);}}
int main(int argc,char**argv){
 int groups=argc>1?atoi(argv[1]):256, tokens=argc>2?atoi(argv[2]):32;
 const int N=4096,K=4096;
 cublasLtHandle_t lt;ck(cublasLtCreate(&lt),"create");
 cublasLtMatrixLayout_t ad,bd,cd;int64_t K64=K,N64=N;
 ck(cublasLtMatrixLayoutCreate(&ad,CUDA_R_16BF,K,N,K),"A");
 ck(cublasLtMatrixLayoutCreate(&bd,CUDA_R_16BF,K,tokens,K),"B");
 ck(cublasLtMatrixLayoutCreate(&cd,CUDA_R_16BF,N,tokens,N),"D");
 for(auto d: {ad,bd,cd}){
  uint32_t order=CUBLASLT_ORDER_COL,mode=CUBLASLT_BATCH_MODE_POINTER_ARRAY;
  int count=groups;int64_t stride=0;
  ck(cublasLtMatrixLayoutSetAttribute(d,CUBLASLT_MATRIX_LAYOUT_ORDER,&order,sizeof(order)),"order");
  ck(cublasLtMatrixLayoutSetAttribute(d,CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,&count,sizeof(count)),"count");
  ck(cublasLtMatrixLayoutSetAttribute(d,CUBLASLT_MATRIX_LAYOUT_BATCH_MODE,&mode,sizeof(mode)),"mode");
  ck(cublasLtMatrixLayoutSetAttribute(d,CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,&stride,sizeof(stride)),"stride");
 }
 cublasLtMatmulDesc_t op;ck(cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F),"op");
 cublasOperation_t ta=CUBLAS_OP_N,tb=CUBLAS_OP_N;
 ck(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&ta,sizeof(ta)),"ta");
 ck(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSB,&tb,sizeof(tb)),"tb");
 cublasLtMatmulPreference_t pref;ck(cublasLtMatmulPreferenceCreate(&pref),"pref");
 size_t ws=1024*1024*32;
 ck(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&ws,sizeof(ws)),"ws");
 for(auto d: {ad,bd,cd}) {
  uint32_t g=CUBLASLT_CLUSTER_SHAPE_AUTO;
  (void) d; (void) g;
 }
 cublasLtMatmulHeuristicResult_t results[16];int nr=0;
 auto st=cublasLtMatmulAlgoGetHeuristic(lt,op,ad,bd,cd,cd,pref,16,results,&nr);
 printf("POINTER_ARRAY groups=%d tokens=%d heuristic=%d algorithms=%d\n",groups,tokens,st,nr);
 if(st)return 4;
 BF16 *a,*b,*c;
 ck(cudaMalloc(&a,(size_t)N*K*2),"alloc A");ck(cudaMalloc(&b,(size_t)tokens*K*2),"alloc B");ck(cudaMalloc(&c,(size_t)N*tokens*2),"alloc D");
 ck(cudaMemset(a,0,(size_t)N*K*2),"set A");ck(cudaMemset(b,0,(size_t)tokens*K*2),"set B");ck(cudaMemset(c,0,(size_t)N*tokens*2),"set D");
 std::vector<BF16*>pd(groups);
 for(int i=0;i<groups;i++)pd[i]=c;
 BF16 **dp;ck(cudaMalloc(&dp,groups*sizeof(dp[0])),"dp");ck(cudaMemcpy(dp,pd.data(),groups*sizeof(dp[0]),cudaMemcpyHostToDevice),"copy dp");
 std::vector<BF16*>pa(groups,a),pb(groups,b);BF16 **da,**db;ck(cudaMalloc(&da,groups*8),"a");ck(cudaMalloc(&db,groups*8),"b");
 ck(cudaMemcpy(da,pa.data(),groups*8,cudaMemcpyHostToDevice),"ca");ck(cudaMemcpy(db,pb.data(),groups*8,cudaMemcpyHostToDevice),"cb");
 float alpha=1,beta=0;
 ck(cublasLtMatmul(lt,op,&alpha,da,ad,db,bd,&beta,dp,cd,dp,cd,&results[0].algo,NULL,0,0),"matmul");
 ck(cudaDeviceSynchronize(),"sync");printf("SUCCESS groups=%d tokens=%d init calls complete\n",groups,tokens);
}
