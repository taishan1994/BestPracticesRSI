#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>

torch::Tensor feature_major(torch::Tensor x,torch::Tensor w) {
 const int tokens=x.size(0),width=w.size(0),K=x.size(1);
 TORCH_CHECK(x.is_cuda()&&w.is_cuda()&&x.scalar_type()==torch::kBFloat16&&w.scalar_type()==torch::kBFloat16,"bf16 GPU");
 TORCH_CHECK(w.size(1)==K,"shape");
 auto out=torch::zeros({width,tokens},x.options());
 static cublasHandle_t handle=nullptr;
 if(handle==nullptr)TORCH_CHECK(cublasCreate(&handle)==CUBLAS_STATUS_SUCCESS,"cuBLAS");
 TORCH_CHECK(cublasSetStream(handle,at::cuda::getCurrentCUDAStream())==CUBLAS_STATUS_SUCCESS,"stream");
 const float alpha=1.f,beta=0.f;
 const auto status=cublasGemmEx(handle,CUBLAS_OP_N,CUBLAS_OP_N,
  tokens,width,K,&alpha,x.data_ptr(),CUDA_R_16BF,K,
  w.data_ptr(),CUDA_R_16BF,K,&beta,out.data_ptr(),CUDA_R_16BF,tokens,
  CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT);
 TORCH_CHECK(status==CUBLAS_STATUS_SUCCESS,"feature-major GEMM: ",int(status));
 return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("feature_major",&feature_major);}
