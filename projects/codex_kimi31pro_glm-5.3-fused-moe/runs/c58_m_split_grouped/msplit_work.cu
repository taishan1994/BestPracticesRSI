// M-split, original T/N mapping, exact BF16 operation with FP32 accumulation.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublas_v2.h>
#include <vector>
namespace {
using BF16=__nv_bfloat16;
void check(cudaError_t e){TORCH_CHECK(e==cudaSuccess,cudaGetErrorString(e));}
}
torch::Tensor split_m(torch::Tensor x,torch::Tensor weights,std::vector<int64_t>rows,int64_t cap){
 TORCH_CHECK(cap>=1&&x.is_cuda()&&x.is_contiguous()&&weights.is_contiguous());
 TORCH_CHECK(x.dim()==2&&weights.dim()==3&&x.size(1)==weights.size(2)&&weights.size(0)==int64_t(rows.size()));
 int width=weights.size(1),reduction=x.size(1);
 auto out=torch::empty({x.size(0),width},x.options());
 std::vector<int>m,n,k,lda,ldb,ldc,batch;
 std::vector<cublasOperation_t>ta,tb;std::vector<float>alpha,beta;
 std::vector<int64_t>ptr;
 int64_t cursor=0;
 for(int g=0;g<int(rows.size());g++){
  TORCH_CHECK(rows[g]>0,"C58 nonempty groups");
  for(int64_t off=0;off<rows[g];off+=cap){
   int rows_here=std::min<int64_t>(cap,rows[g]-off);
   m.push_back(width);n.push_back(rows_here);k.push_back(reduction);
   lda.push_back(reduction);ldb.push_back(reduction);ldc.push_back(width);batch.push_back(1);
   ta.push_back(CUBLAS_OP_T);tb.push_back(CUBLAS_OP_N);alpha.push_back(1.f);beta.push_back(0.f);
   ptr.push_back((int64_t)(static_cast<const BF16*>(weights.data_ptr())+(int64_t)g*width*reduction));
   ptr.push_back((int64_t)(static_cast<const BF16*>(x.data_ptr())+(cursor+off)*reduction));
   ptr.push_back((int64_t)((BF16*)out.data_ptr()+(cursor+off)*width));
  }
  cursor+=rows[g];
 }
 TORCH_CHECK(cursor==x.size(0),"C58 row range");
 int groups=n.size(); // Interleaved triples are layout-transformed with new scratch.
 std::vector<int64_t>ordered(3*groups);
 for(int g=0;g<groups;g++){
  ordered[g]=ptr[3*g];ordered[g+groups]=ptr[3*g+1];ordered[g+2*groups]=ptr[3*g+2];
 }
 auto stream=at::cuda::getCurrentCUDAStream();
 auto ptr_device=torch::empty({3*groups},torch::kLong).cuda();
 check(cudaMemcpyAsync(ptr_device.data_ptr(),ordered.data(),ordered.size()*8,cudaMemcpyHostToDevice,stream));
 static cublasHandle_t handle;if(!handle)TORCH_CHECK(cublasCreate(&handle)==CUBLAS_STATUS_SUCCESS,"blas create");
 TORCH_CHECK(cublasSetStream(handle,stream)==CUBLAS_STATUS_SUCCESS,"blas stream");
 auto p=ptr_device.data_ptr<int64_t>();
 auto rc=cublasGemmGroupedBatchedEx(handle,ta.data(),tb.data(),m.data(),n.data(),k.data(),alpha.data(),reinterpret_cast<const void*const*>(p),CUDA_R_16BF,lda.data(),reinterpret_cast<const void*const*>(p+groups),CUDA_R_16BF,ldb.data(),beta.data(),reinterpret_cast<void*const*>(p+2*groups),CUDA_R_16BF,ldc.data(),groups,batch.data(),CUBLAS_COMPUTE_32F);
 TORCH_CHECK(rc==CUBLAS_STATUS_SUCCESS,"C58 grouped",int(rc));check(cudaGetLastError());
 return out;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("split_m",&split_m);}
