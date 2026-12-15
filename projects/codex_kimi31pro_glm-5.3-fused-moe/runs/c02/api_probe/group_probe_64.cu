#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublas_v2.h>
#include <vector>
static void blas_ok(cublasStatus_t s) { TORCH_CHECK(s == CUBLAS_STATUS_SUCCESS, "cuBLAS status ", int(s)); }
static void cuda_ok(cudaError_t s) { TORCH_CHECK(s == cudaSuccess, cudaGetErrorString(s)); }
std::vector<torch::Tensor> grouped_probe(torch::Tensor x, torch::Tensor w) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type()==torch::kFloat64 && x.dim()==3 && x.size(1)==1);
  TORCH_CHECK(w.is_cuda() && w.is_contiguous() && x.scalar_type()==w.scalar_type());
  int batch=w.size(0), k=w.size(2), m=w.size(1);
  auto expected=x.bmm(w.transpose(1,2));
  auto y=torch::empty_like(expected);
  std::vector<void*> a(batch),b(batch),c(batch);
  for(int i=0;i<batch;++i){a[i]=w[i].data_ptr();b[i]=x[i].data_ptr();c[i]=y[i].data_ptr();}
  std::vector<int64_t> dimensions={m,1,k,k,1,m};
  int64_t* d=dimensions.data();
  cublasOperation_t op=CUBLAS_OP_N;
  double alpha=1.,beta=0.;
  int64_t sizes=1;
  auto stream=at::cuda::getCurrentCUDAStream();
  blas_ok(cublasSetStream(at::cuda::getCurrentCUDABlasHandle(),stream));
  auto status=cublasGemmGroupedBatchedEx_64(at::cuda::getCurrentCUDABlasHandle(),
    &op,&op,d,d+1,d+2,&alpha,(const void* const*)a.data(),CUDA_R_64F,d+3,
    (const void* const*)b.data(),CUDA_R_64F,d+4,&beta,(void* const*)c.data(),CUDA_R_64F,d+5,
    batch,&sizes,CUBLAS_COMPUTE_64F);
  blas_ok(status);cuda_ok(cudaGetLastError());
  return {y,expected};
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("grouped_probe", &grouped_probe); }
