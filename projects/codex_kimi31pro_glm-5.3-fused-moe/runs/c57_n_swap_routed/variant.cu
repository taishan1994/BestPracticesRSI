// C57: test whether transposed routed GEMMs improve the native small-row path.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublas_v2.h>
#include <vector>
#include <numeric>

namespace {
constexpr int H=4096,I=2048,E=256,K=8;
using BF16=__nv_bfloat16;
inline void ck(cudaError_t e,const char*where){TORCH_CHECK(e==cudaSuccess,where,": ",cudaGetErrorString(e));}

// C=A * B where A=weight[K,N] col-major and B=X^T[K,R] row-major.
// B^T therefore retains X[R,K] exactly, but the different operation
// orientation lets the grouped implementation choose its wider-N kernel.
// C is column-major [N,R], which is materialized for transpose_epilogue.
torch::Tensor transposed(torch::Tensor x,torch::Tensor weights,std::vector<int64_t> counts){
 TORCH_CHECK(x.is_cuda()&&x.is_contiguous()&&weights.is_cuda()&&weights.is_contiguous());
 TORCH_CHECK(x.scalar_type()==torch::kBFloat16&&weights.scalar_type()==torch::kBFloat16);
 TORCH_CHECK(x.dim()==2&&weights.dim()==3&&weights.size(2)==x.size(1));
 int groups=counts.size(),n=weights.size(1),k=x.size(1),nroutes=x.size(0);
 auto ct=torch::empty({n,nroutes},x.options());
 auto placeholders=torch::empty({0},x.options());(void)placeholders;
 std::vector<cublasOperation_t>ta(groups,CUBLAS_OP_T),tb(groups,CUBLAS_OP_N);
 std::vector<int>m(groups,n),nn,kk(groups,k),ldw(groups,k),ldx(groups,k),ldc,batches(groups,1);
 std::vector<float>a(groups,1.f),b(groups,0.f);std::vector<int64_t>ptr(3*groups);
 int64_t off=0;
 for(int g=0;g<groups;g++){
  nn.push_back(counts[g]);ldc.push_back(nroutes);
  ptr[g]=(int64_t)weights.data_ptr()+ (int64_t)g*n*k*2;
  ptr[groups+g]=(int64_t)x.data_ptr()+off*k*2;
  ptr[g+2*groups]=(int64_t)ct.data_ptr()+off*2;off+=counts[g];
 }
 TORCH_CHECK(off==nroutes,"row cursor mismatch");
 std::vector<torch::Tensor>lifetime;
 lifetime.push_back(torch::empty({3*groups},torch::kLong).cuda());
 auto p=lifetime.back().data_ptr<int64_t>();auto stream=at::cuda::getCurrentCUDAStream();
 ck(cudaMemcpyAsync(p,ptr.data(),ptr.size()*8,cudaMemcpyHostToDevice,stream),"C56 pointers");
 static cublasHandle_t h;if(!h)TORCH_CHECK(cublasCreate(&h)==CUBLAS_STATUS_SUCCESS,"C57 create");
 TORCH_CHECK(cublasSetStream(h,stream)==CUBLAS_STATUS_SUCCESS,"stream");
 auto rc=cublasGemmGroupedBatchedEx(h,ta.data(),tb.data(),m.data(),nn.data(),kk.data(),a.data(),(const void*const*)p,CUDA_R_16BF,ldw.data(),(const void*const*)(p+groups),CUDA_R_16BF,ldx.data(),b.data(),(void*const*)(p+2*groups),CUDA_R_16BF,ldc.data(),groups,batches.data(),CUBLAS_COMPUTE_32F);
 TORCH_CHECK(rc==CUBLAS_STATUS_SUCCESS,"C57 grouped",int(rc));ck(cudaGetLastError(),"C57 launch");
 return ct;
}
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("transposed",&transposed);}
