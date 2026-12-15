#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublas_v2.h>
namespace {
torch::Tensor gemm_blas(torch::Tensor x,torch::Tensor w){
 TORCH_CHECK(x.is_cuda()&&w.is_cuda()&&x.scalar_type()==torch::kBFloat16&&w.scalar_type()==torch::kBFloat16&&x.size(1)==w.size(1),"shape");
 auto y=torch::empty({x.size(0),w.size(0)},x.options());
 auto h=at::cuda::getCurrentCUDABlasHandle();float a=1,b=0;
 auto st=cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,w.size(0),x.size(0),x.size(1),&a,w.data_ptr(),CUDA_R_16BF,x.size(1),x.data_ptr(),CUDA_R_16BF,x.size(1),&b,y.data_ptr(),CUDA_R_16BF,w.size(0),CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT);
 TORCH_CHECK(st==CUBLAS_STATUS_SUCCESS,"blas",int(st));
 return y;
}
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("gemm_blas",&gemm_blas);}
