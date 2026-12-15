#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublas_v2.h>
#include <vector>
#include <cstdio>
static void blas_ok(cublasStatus_t s,const char*where) { TORCH_CHECK(s==CUBLAS_STATUS_SUCCESS,where," cublas=",int(s)); }
static void cuda_ok(cudaError_t e,const char*where) { TORCH_CHECK(e==cudaSuccess,where," cuda=",cudaGetErrorString(e)); }
std::vector<torch::Tensor> direct(torch::Tensor x,torch::Tensor w) {
 auto h=at::cuda::getCurrentCUDABlasHandle();auto stream=at::cuda::getCurrentCUDAStream();
 blas_ok(cublasSetStream(h,stream),"setstream");
 int N=x.size(0),K=w.size(1);
 auto std_ex=torch::empty({N,K},x.options());
 // Cublas C-N-N computes output = x * w directly, matching row-major W.
 float alpha=1.f,beta=0.f;cublasOperation_t op=CUBLAS_OP_N;
 blas_ok(cublasGemmEx(h,op,op,K,N,K,&alpha,w.data_ptr(),CUDA_R_16BF,K,x.data_ptr(),CUDA_R_16BF,K,&beta,std_ex.data_ptr(),CUDA_R_16BF,K,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT),"cublas nontranspose");
 auto trans=torch::empty({N,K},x.options());op=CUBLAS_OP_T;
 blas_ok(cublasGemmEx(h,op,op,2048,N,K,&alpha,w.data_ptr(),CUDA_R_16BF,K,x.data_ptr(),CUDA_R_16BF,K,&beta,trans.data_ptr(),CUDA_R_16BF,2048,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT),"cublas transpose");
 return {std_ex,trans};
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("direct",&direct);}
