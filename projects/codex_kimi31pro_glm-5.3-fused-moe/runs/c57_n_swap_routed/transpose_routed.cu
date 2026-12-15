// C57: independent two-group GEMM. Exact BF16 inputs, FP32 accumulate.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublas_v2.h>
#include <vector>
#include <numeric>
namespace {
constexpr int E=256;
inline void ck(cudaError_t e,const char*what){TORCH_CHECK(e==cudaSuccess,what,cudaGetErrorString(e));}
void emit(cudaStream_t stream,int groups,const std::vector<int>&m,const std::vector<int>&n,
 int k,bool swapped,const std::vector<const void*>&A,const std::vector<const void*>&B,
 const std::vector<void*>&C,std::vector<torch::Tensor>&hold){
 if(!groups)return;
 int64_t acc=0;std::vector<int> lacc(groups);
 for(int g=0;g<groups;){int end=g;
  if(swapped){while(end+1<groups && n[end+1]/128==n[g]/128)++end;}
  else{while(end+1<groups && m[end+1]/128==m[g]/128)++end;}
  int sz=end-g+1;
  std::vector<int64_t> ptr(3*sz);
  std::vector<cublasOperation_t>ta(sz,swapped?CUBLAS_OP_N:CUBLAS_OP_T),tb(sz,swapped?CUBLAS_OP_T:CUBLAS_OP_N);
  std::vector<float>alpha(sz,1.f),beta(sz,0.f);std::vector<int>batch(sz,1),oms(sz),ons(sz),ks(sz,k),lda(sz),ldb(sz),ldc(sz);
  for(int i=0;i<sz;i++){ptr[i]=(int64_t)B[g+i];ptr[sz+i]=(int64_t)A[g+i];ptr[2*sz+i]=(int64_t)C[g+i];oms[i]=swapped?m[g+i]:n[g+i];ons[i]=swapped?n[g+i]:m[g+i];lda[i]=swapped?n[g+i]:k;ldb[i]=k;ldc[i]=swapped?acc+n[g+i]:n[g+i];}
  hold.emplace_back(torch::empty({3*sz},torch::kLong).cuda());auto p=hold.back().data_ptr();
  ck(cudaMemcpyAsync(p,ptr.data(),ptr.size()*8,cudaMemcpyHostToDevice,stream),"n-swap pointers");
  static cublasHandle_t h;if(!h)TORCH_CHECK(cublasCreate(&h)==CUBLAS_STATUS_SUCCESS,"create");
  TORCH_CHECK(cublasSetStream(h,stream)==CUBLAS_STATUS_SUCCESS,"stream");
  auto rc=cublasGemmGroupedBatchedEx(h,ta.data(),tb.data(),oms.data(),ons.data(),ks.data(),alpha.data(),(const void*const*)p,CUDA_R_16BF,lda.size()?swapped?lda.data():lda.data():nullptr, (const void*const*)(p+sz),CUDA_R_16BF,ldb.data(),beta.data(),(void*const*)(p+2*sz),CUDA_R_16BF,ldc.data(),sz,batch.data(),CUBLAS_COMPUTE_32F);
  TORCH_CHECK(rc==CUBLAS_STATUS_SUCCESS,"C57 gemm rc",int(rc));ck(cudaGetLastError(),"C57 gemm");
  g=end+1;
 }
}
}
torch::Tensor routed_transpose(torch::Tensor x,torch::Tensor w,std::vector<int64_t> counts){
 TORCH_CHECK(x.dim()==2&&w.dim()==3&&w.size(2)==x.size(1),"geometry");
 auto out=torch::empty({x.size(0),w.size(1)},x.options());
 std::vector<int>rows(counts.size());std::iota(rows.begin(),rows.end(),0);size_t base=0;
 std::vector<const void*>A,B;std::vector<void*>C;
 for(int e=0;e<counts.size();e++){
  if(counts[e]>0){A.push_back((char*)x.data_ptr()+base*x.stride(0)*2);B.push_back((char*)w.data_ptr()+(int64_t)e*w.size(1)*w.size(2)*2);C.push_back((char*)out.data_ptr()+base*out.stride(0)*2);base+=counts[e];}
 }
 auto stream=at::cuda::getCurrentCUDAStream();std::vector<torch::Tensor>hold;
 // First bake the hardware contract. N=raw weight rows; M=routing rows; K unchanged.
 // Form: C=A(weight,Col)^T * B(X,Col,lda=x.stride(0)). This is a mathematical
 // row-major X-view through a wider leading dimension for each packed row.
 std::vector<int> m(counts),n(counts.size(),w.size(1));std::vector<int64_t>l(x.stride(0));
 emit(stream,m.size(),counts,n,x.size(1),false,A,B,C,hold);
 return out;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("routed_transpose",&routed_transpose);}
