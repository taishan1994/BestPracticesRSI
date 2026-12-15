#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>

using bf = __nv_bfloat16;
static void cb(cublasStatus_t s, const char* place) {
  if (s != CUBLAS_STATUS_SUCCESS) {
    std::fprintf(stderr, "%s: cublas status %d\n", place, int(s));
    std::exit(2);
  }
}
static void cu(cudaError_t s, const char* place) {
  if (s != cudaSuccess) {
    std::fprintf(stderr, "%s: %s\n", place, cudaGetErrorString(s));
    std::exit(3);
  }
}
static void set(cublasLtMatrixLayout_t d, cublasLtMatrixLayoutAttribute_t where, const void* p, size_t bytes, const char* what) {
  auto s = cublasLtMatrixLayoutSetAttribute(d, where, p, bytes);
  std::printf("layout %s(%d) returned %d\n", what, int(where), int(s));
  cb(s, what);
}
int main(int argc,char**argv) {
  int groups=2; const int K=64, N=3, M=32;
  std::vector<bf> hA(groups*N*K), hB(groups*K*M), hD(groups*N*M);
  for (int g=0;g<groups;g++) {
    for(int i=0;i<N*K;i++) hA[g*N*K+i]=__float2bfloat16(0.01f*(1+(i&7)));
    for(int i=0;i<K*M;i++) hB[g*K*M+i]=__float2bfloat16((i%11==0 ? 1.0f : 0.0f));
  }
  bf *dA, *dB, *dD;
  cu(cudaMalloc(&dA,hA.size()*2),"Aalloc");
  cu(cudaMalloc(&dB,hB.size()*2),"Balloc");
  cu(cudaMalloc(&dD,hD.size()*2),"Dalloc");
  cu(cudaMemcpy(dA,hA.data(),hA.size()*2,cudaMemcpyHostToDevice),"Acp");
  cu(cudaMemcpy(dB,hB.data(),hB.size()*2,cudaMemcpyHostToDevice),"Bcp");
  std::vector<void*> A(groups),B(groups),D(groups);
  for(int g=0;g<groups;g++) {
    A[g]=dA+g*N*K; B[g]=dB+g*K*M; D[g]=dD+g*N*M;
  }
  void **devA,**devB,**devD;
  cu(cudaMalloc(&devA,groups*sizeof(void*)),"pa");cu(cudaMalloc(&devB,groups*sizeof(void*)),"pb");cu(cudaMalloc(&devD,groups*sizeof(void*)),"pd");
  cu(cudaMemcpy(devA,A.data(),groups*sizeof(void*),cudaMemcpyHostToDevice),"pa_copy");
  cu(cudaMemcpy(devB,B.data(),groups*sizeof(void*),cudaMemcpyHostToDevice),"pb_copy");
  cu(cudaMemcpy(devD,D.data(),groups*sizeof(void*),cudaMemcpyHostToDevice),"pd_copy");
  int64_t *rows,*colsA,*colsB,*lds,*ldd;
  const int64_t dims[5][2]={{K,K},{N,N},{M,M},{K,K},{N,N}};
  void** arrays[]={(void**)&rows,(void**)&colsA,(void**)&colsB,(void**)&lds,(void**)&ldd};
  for(int i=0;i<5;i++){
    cu(cudaMalloc(arrays[i],2*sizeof(int64_t)),"dim alloc");
    cu(cudaMemcpy(*arrays[i],dims[i],2*sizeof(int64_t),cudaMemcpyHostToDevice),"dim copy");
  }
  cublasLtHandle_t lt; cb(cublasLtCreate(&lt),"create");
  cublasLtMatrixLayout_t la,lb,ldc;
 cb(cublasLtGroupedMatrixLayoutCreate(&la,CUDA_R_16BF,groups,rows,colsA,lds),"A grouped create");
 cb(cublasLtGroupedMatrixLayoutCreate(&lb,CUDA_R_16BF,groups,rows,colsB,lds),"B grouped create");
 cb(cublasLtGroupedMatrixLayoutCreate(&ldc,CUDA_R_16BF,groups,colsA,colsB,ldd),"D grouped create");
  for(auto d:std::vector<cublasLtMatrixLayout_t>{la,lb,ldc}) {
    uint32_t bat=CUBLASLT_BATCH_MODE_GROUPED;
    int gc=groups;
    set(d,CUBLASLT_MATRIX_LAYOUT_BATCH_MODE,&bat,4,"batchMode");
    set(d,CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,&gc,4,"batchCount");
    auto width=CUBLASLT_INTEGER_WIDTH_64;
    set(d,CUBLASLT_GROUPED_MATRIX_LAYOUT_ROWS_COLS_ARRAY_INTEGER_WIDTH,&width,sizeof(width),"dim width");
    set(d,CUBLASLT_GROUPED_MATRIX_LAYOUT_LD_ARRAY_INTEGER_WIDTH,&width,sizeof(width),"ld width");
  }
 int64_t ldax=K, cax=N, cbx=M, cdx=N, ldbx=M;
 set(la,CUBLASLT_MATRIX_LAYOUT_ROWS,&ldax,sizeof ldax,"explicit A rows");
 set(la,CUBLASLT_MATRIX_LAYOUT_COLS,&cax,sizeof cax,"explicit A cols");
 set(la,CUBLASLT_GROUPED_MATRIX_LAYOUT_ROWS_ARRAY,rows,sizeof rows,"rowsA");
  set(la,CUBLASLT_GROUPED_MATRIX_LAYOUT_COLS_ARRAY,colsA,sizeof colsA,"colsA");
  set(la,CUBLASLT_GROUPED_MATRIX_LAYOUT_LD_ARRAY,lds,sizeof lds,"ldA");
 set(lb,CUBLASLT_MATRIX_LAYOUT_ROWS,&ldax,sizeof ldax,"explicit B rows");
 set(lb,CUBLASLT_MATRIX_LAYOUT_COLS,&cbx,sizeof cbx,"explicit B cols");
 set(lb,CUBLASLT_GROUPED_MATRIX_LAYOUT_ROWS_ARRAY,rows,sizeof rows,"rowsB");
  set(lb,CUBLASLT_GROUPED_MATRIX_LAYOUT_COLS_ARRAY,colsB,sizeof colsB,"colsB");
  set(lb,CUBLASLT_GROUPED_MATRIX_LAYOUT_LD_ARRAY,lds,sizeof lds,"ldB");
 set(ldc,CUBLASLT_MATRIX_LAYOUT_ROWS,&cdx,sizeof cdx,"explicit D rows");
 set(ldc,CUBLASLT_MATRIX_LAYOUT_COLS,&cbx,sizeof cbx,"explicit D cols");
 set(ldc,CUBLASLT_GROUPED_MATRIX_LAYOUT_ROWS_ARRAY,colsA,sizeof colsA,"rowsD");
  set(ldc,CUBLASLT_GROUPED_MATRIX_LAYOUT_COLS_ARRAY,colsB,sizeof colsB,"colsD");
  set(ldc,CUBLASLT_GROUPED_MATRIX_LAYOUT_LD_ARRAY,ldd,sizeof ldd,"ldD");
  cublasLtMatmulDesc_t op;
  cb(cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F),"op");
  if(argc>1){cublasOperation_t ta=CUBLAS_OP_T;cb(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&ta,sizeof ta),"transposeA");}
  cublasLtMatmulPreference_t pref; cb(cublasLtMatmulPreferenceCreate(&pref),"pref");
  size_t wb=1<<20;
  cb(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&wb,sizeof wb),"workspace_pref");
  int nr=0; cublasLtMatmulHeuristicResult_t algos[4];
  cb(cublasLtMatmulAlgoGetHeuristic(lt,op,la,lb,ldc,ldc,pref,4,algos,&nr),"getHeuristic");
  void *workspace;cu(cudaMalloc(&workspace,wb),"workspace");
  float alpha=1,beta=0;
  cublasLtMatmul(lt,op,&alpha,devA,la,devB,lb,&beta,devD,ldc,devD,ldc,&algos[0].algo,workspace,wb,0);
  cu(cudaGetLastError(),"launch");
  cu(cudaDeviceSynchronize(),"sync");
  cu(cudaMemcpy(hD.data(),dD,hD.size()*2,cudaMemcpyDeviceToHost),"read");
  double maxErr=0;
  for(int g=0;g<groups;g++)for(int r=0;r<N;r++)for(int c=0;c<M;c++) {
    float expected=0;
    for(int k=0;k<K;k++)expected+=__bfloat162float(hA[g*N*K+r*K+k])*__bfloat162float(hB[g*K*M+k*M+c]);
    maxErr=std::max(maxErr,(double)std::abs(expected-__bfloat162float(hD[g*N*M+r*M+c])));
  }
  std::printf("SUCCESS_N=%d maxerr=%g\n",nr,maxErr);
  return maxErr<.01 ? 0 : 7;
}
