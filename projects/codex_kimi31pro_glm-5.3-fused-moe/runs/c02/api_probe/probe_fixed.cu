#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublas_v2.h>
#include <vector>
std::vector<torch::Tensor> grouped(torch::Tensor x, torch::Tensor w, torch::Tensor rows) {
  int batch=w.size(0), m=w.size(1), k=w.size(2);
  auto y=torch::empty_like(x.new_empty({int(x.size(0)),m}));
  auto lists=torch::empty({3,batch},x.options().dtype(torch::kLong));
  std::vector<int64_t> host(3*batch);
  std::vector<cublasOperation_t> ops(batch,CUBLAS_OP_T),opb(batch,CUBLAS_OP_N);
  std::vector<int> ms(batch,m),ns(batch),ks(batch,k),ldas(batch,k),ldbs(batch,k),ldcs(batch,m),groups(batch,1);
  std::vector<float> alphas(batch,1.f),betas(batch,0.f);
  int64_t offset=0;
  for(int i=0;i<batch;++i){
    ns[i]=rows[i].item<int>();
    host[i]=reinterpret_cast<int64_t>(w[i].data_ptr());
    host[batch+i]=reinterpret_cast<int64_t>(x.data_ptr())+offset*k*sizeof(__nv_bfloat16);
    host[2*batch+i]=reinterpret_cast<int64_t>(y.data_ptr())+offset*m*sizeof(__nv_bfloat16);
    offset+=ns[i];
  }
  auto stream=at::cuda::getCurrentCUDAStream();
  auto result=cudaMemcpyAsync(lists.data_ptr(),host.data(),host.size()*sizeof(int64_t),cudaMemcpyHostToDevice,stream);
  TORCH_CHECK(result==cudaSuccess,cudaGetErrorString(result));
  auto* list=(void* const*)lists.data_ptr();
  auto status=cublasGemmGroupedBatchedEx(at::cuda::getCurrentCUDABlasHandle(),ops.data(),opb.data(),
    ms.data(),ns.data(),ks.data(),alphas.data(),list,CUDA_R_16BF,ldas.data(),list+batch,CUDA_R_16BF,ldbs.data(),betas.data(),
    (void*const*)(list+2*batch),CUDA_R_16BF,ldcs.data(),batch,groups.data(),CUBLAS_COMPUTE_32F);
  TORCH_CHECK(status==CUBLAS_STATUS_SUCCESS,"grouped status ",int(status));
  return {y};
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("grouped",&grouped);}
