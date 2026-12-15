#include <cublasLt.h>
#include <cuda_bf16.h>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <algorithm>
static void blas(cublasStatus_t s,const char*where){if(s!=CUBLAS_STATUS_SUCCESS){std::fprintf(stderr,"%s error %d\n",where,int(s));exit(1);}}
static void cuda_ok(cudaError_t s,const char*where){if(s!=cudaSuccess){std::fprintf(stderr,"%s: %s\n",where,cudaGetErrorString(s));exit(1);}}
static void*dev(const void*source,size_t bytes){void*p;cuda_ok(cudaMalloc(&p,bytes),"alloc");cuda_ok(cudaMemcpy(p,source,bytes,cudaMemcpyHostToDevice),"copy");return p;}
static void attr(cublasLtHandle_t h,cublasLtMatrixLayout_t d,cublasLtMatrixLayoutAttribute_t a,const void*p,size_t size){blas(cublasLtMatrixLayoutSetAttribute(d,a,p,size),"set layout");}
int main(){
 int groups=1,K=64,N[]={3,1},M=32;
 std::vector<__nv_bfloat16> ah(groups*3*K),bh(groups*M*K),out(groups*3*M);
 for(auto&o:out)o=__float2bfloat16(-777.0f);
 for(int i=0;i<ah.size();++i)ah[i]=__float2bfloat16((i%37-18)*.03125f);
 for(int i=0;i<bh.size();++i)bh[i]=__float2bfloat16((i%53-26)*.015625f);
 auto a=(__nv_bfloat16*)dev(ah.data(),ah.size()*2),b=(__nv_bfloat16*)dev(bh.data(),bh.size()*2);
 auto y=(__nv_bfloat16*)malloc(out.size()*2);cuda_ok(cudaMalloc((void**)&y,out.size()*2),"output");
 std::vector<void*> ap={(void*)a,(void*)(a+3*K)},bp={(void*)b,(void*)(b+M*K)},yp={(void*)y,(void*)(y+3*M)};
 auto dpA=(void**)dev(ap.data(),ap.size()*8),dpB=(void**)dev(bp.data(),bp.size()*8),dpY=(void**)dev(yp.data(),8);
 std::vector<std::vector<int64_t>> dims={{K,K},{N[0],N[1]},{M,M},{N[0],N[1]}};
  int64_t firstN=3;
  int64_t ldv[]={K,K};
  uint64_t avgred=K,avgrow=3,avgcol=M;
  auto dK=dev(dims[0].data(),16),dN=dev(dims[1].data(),16),dM=dev(dims[2].data(),16),dNx=dev(dims[3].data(),16);
 cublasLtHandle_t lt;blas(cublasLtCreate(&lt),"lt");
 cublasLtMatrixLayout_t ad,bd,yd;
 blas(cublasLtGroupedMatrixLayoutCreate(&ad,CUDA_R_16BF,groups,dK,dN,ldv),"A");
 blas(cublasLtGroupedMatrixLayoutCreate(&bd,CUDA_R_16BF,groups,dK,dM,ldv),"B");
 blas(cublasLtGroupedMatrixLayoutCreate(&yd,CUDA_R_16BF,groups,dNx,dM,&firstN),"D");
 for(auto d:{ad,bd,yd}){
 uint32_t mode=CUBLASLT_BATCH_MODE_GROUPED,order=CUBLASLT_ORDER_ROW;
  cublasLtIntegerWidth_t width=CUBLASLT_INTEGER_WIDTH_64;
  int count=groups;
  attr(lt,d,CUBLASLT_MATRIX_LAYOUT_BATCH_MODE,&mode,4);attr(lt,d,CUBLASLT_MATRIX_LAYOUT_ORDER,&order,4);
  attr(lt,d,CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,&count,4);
  attr(lt,d,CUBLASLT_GROUPED_MATRIX_LAYOUT_LD_ARRAY_INTEGER_WIDTH,&width,4);
  attr(lt,d,CUBLASLT_GROUPED_MATRIX_LAYOUT_ROWS_COLS_ARRAY_INTEGER_WIDTH,&width,4);
 }
 cublasLtMatmulDesc_t op;blas(cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F),"op");
 cublasOperation_t ta=CUBLAS_OP_N,tb=CUBLAS_OP_N;
 blas(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&ta,sizeof(ta)),"ta");
 blas(cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSB,&tb,sizeof(tb)),"tb");
 cublasLtMatmulPreference_t pref;blas(cublasLtMatmulPreferenceCreate(&pref),"pref");
 size_t wb=1<<20;blas(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&wb,8),"workspace");
  auto s1=cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_GROUPED_AVERAGE_REDUCTION_DIM,&avgred,8);
 printf("HINT_AVERAGE_K_STATUS %d\n",s1);
 blas(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_GROUPED_DESC_D_AVERAGE_ROWS,&avgrow,8),"avgR");
 blas(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_GROUPED_DESC_D_AVERAGE_COLS,&avgcol,8),"avgC");
 cublasLtMatmulHeuristicResult_t results[4];int nr=0;
 blas(cublasLtMatmulAlgoGetHeuristic(lt,op,ad,bd,yd,yd,pref,4,results,&nr),"heuristic");printf("ALGOS %d\n",nr);
 if(nr){
  void*ws=malloc(wb);cuda_ok(cudaMalloc(&ws,wb),"ws");float alpha=1,beta=0;
  blas(cublasLtMatmul(lt,op,&alpha,dpA,ad,dpB,bd,&beta,dpY,yd,dpY,yd,&results[0].algo,ws,wb,0),"run");
  cuda_ok(cudaGetLastError(),"launch");cuda_ok(cudaDeviceSynchronize(),"sync");
  std::vector<__nv_bfloat16> actual(out.size());cuda_ok(cudaMemcpy(actual.data(),y,out.size()*2,cudaMemcpyDeviceToHost),"readback");
  double error=0;
  for(int e=0;e<groups;e++)for(int r=0;r<N[e];r++)for(int m=0;m<M;m++){
   float ref=0;
   for(int i=0;i<static_cast<int>(std::min<size_t>(actual.size(),32));++i)
   error=std::max(error,(double)std::abs(ref-__bfloat162float(actual[(e*3+r)*M+m])));
  }
  printf("GROUP_TIMECHECK status 0 max_abs_diff %g\n",error);
  if(error>=1e-4){
   for(int i=0;i<static_cast<int>(std::min<size_t>(actual.size(),32));++i)
    printf("Y %d actual %g bf16bits %u\n",i,__bfloat162float(actual[i]),*(uint16_t*)&actual[i]);
  }
  if(error<1e-4)return 0;
 }
 return 2;
}
