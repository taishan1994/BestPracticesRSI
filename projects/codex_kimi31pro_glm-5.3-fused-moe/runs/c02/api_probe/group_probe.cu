#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublas_v2.h>
#include <vector>
static void blas_ok(cublasStatus_t s) { TORCH_CHECK(s == CUBLAS_STATUS_SUCCESS, "cuBLAS status ", int(s)); }
static void cuda_ok(cudaError_t s) { TORCH_CHECK(s == cudaSuccess, cudaGetErrorString(s)); }
std::vector<torch::Tensor> grouped_probe(torch::Tensor x, torch::Tensor w) {
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type()==torch::kBFloat16 && x.dim()==3 && x.size(1)==1);
  TORCH_CHECK(w.is_cuda() && w.is_contiguous() && x.scalar_type()==w.scalar_type());
  int batch=w.size(0), k=w.size(2), m=w.size(1);
  auto expected=x.bmm(w.transpose(1,2));
  auto y=torch::empty_like(expected);
  std::vector<void*> a(batch),b(batch),c(batch);
  for(int i=0;i<batch;++i){a[i]=w[i].data_ptr();b[i]=x[i].data_ptr();c[i]=y[i].data_ptr();}
  std::vector<int> dimensions={m,1,k,k,k,m};
  int* d=dimensions.data();
  cublasOperation_t op=CUBLAS_OP_N;
  float alpha=1.,beta=0.;
  int sizes=1;
  auto stream=at::cuda::getCurrentCUDAStream();
  blas_ok(cublasSetStream(at::cuda::getCurrentCUDABlasHandle(),stream));
  std::vector<int64_t> host(3*batch);
  for(int i=0;i<batch;++i){host[i]=reinterpret_cast<int64_t>(a[i]);host[batch+i]=reinterpret_cast<int64_t>(b[i]);host[2*batch+i]=reinterpret_cast<int64_t>(c[i]);}
  auto arrays=torch::empty({3,batch},x.options().dtype(torch::kLong));
  TORCH_CHECK(cudaMemcpyAsync(arrays.data_ptr(),host.data(),host.size()*sizeof(int64_t),cudaMemcpyHostToDevice,stream)==cudaSuccess);
  auto* list=(void* const*)arrays.data_ptr();
  auto status=cublasGemmGroupedBatchedEx(at::cuda::getCurrentCUDABlasHandle(),
    &op,&op,d,d+1,d+2,&alpha,list,CUDA_R_16BF,d+3,
    list+batch,CUDA_R_16BF,d+4,&beta,(void* const*)list+2*batch,CUDA_R_16BF,d+5,
    1,&sizes,CUBLAS_COMPUTE_32F);
  blas_ok(status);cuda_ok(cudaGetLastError());
  return {y,expected};
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("grouped_probe", &grouped_probe); }
