#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublas_v2.h>
#include <vector>
#include <cuda_bf16.h>
torch::Tensor grouped(torch::Tensor x,torch::Tensor w,int64_t n) {
 int64_t rows=x.size(0),M=w.size(0),K=w.size(1);
 auto out=torch::empty({rows,M},x.options());
 auto ptrs=torch::empty({rows*3},x.options().dtype(torch::kLong));
 std::vector<int64_t>v(rows*3);
 for(int64_t i=0;i<rows;i++){v[i]=(int64_t)x.data_ptr();v[rows+i]=(int64_t)w.data_ptr()+i*M*2*K;v[rows*2+i]=(int64_t)out.data_ptr()+i*M*2;}
 auto stream=at::cuda::getCurrentCUDAStream();
 auto rc=cudaMemcpyAsync(ptrs.data_ptr(),v.data(),v.size()*sizeof(int64_t),cudaMemcpyHostToDevice,stream);
 TORCH_CHECK(rc==cudaSuccess,cudaGetErrorString(rc));
 if(n>=0)rc=cudaDeviceSynchronize(); TORCH_CHECK(rc==cudaSuccess,cudaGetErrorString(rc));
 cublasHandle_t h;
 TORCH_CHECK(cublasCreate(&h)==CUBLAS_STATUS_SUCCESS);
 TORCH_CHECK(cublasSetStream(h,stream)==CUBLAS_STATUS_SUCCESS);
 const auto* a=reinterpret_cast<const void*const*>(ptrs.data_ptr());
 const auto* b=a+rows; void* c=ptrs.data_ptr()+2*rows;
 float alpha=1.0f,beta=0.0f;int one=1;int M32=M,K32=K;
 cublasOperation_t op=CUBLAS_OP_N;
 for(int64_t start=0; start<rows;start+=n) {
  int groups=std::min<int>(n,rows-start);
  const void* const a0=a+start;const void* const b0=b+start;
  auto status=cublasGemmGroupedBatchedEx(h,&op,&op,&M32,&one,&K32,&alpha,
   a0,CUDA_R_16BF,&K32,b0,CUDA_R_16BF,&K32,&beta,
   (void*const*)c+start,CUDA_R_16BF,&M32,groups,&one,CUBLAS_COMPUTE_32F);
  TORCH_CHECK(status==CUBLAS_STATUS_SUCCESS,"cublasStatus=",int(status));
 }
 return out;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("grouped",&grouped);}
