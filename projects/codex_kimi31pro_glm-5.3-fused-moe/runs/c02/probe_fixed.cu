#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublas_v2.h>
#include <vector>
std::vector<torch::Tensor> grouped(torch::Tensor x, torch::Tensor w) {
  printf("list_console=%p w=%p x=%p y=%p\n",x.data_ptr(),x.data_ptr(),w.data_ptr(),w.data_ptr());
  int batch=w.size(0), m=w.size(1), n=x.size(1), k=x.size(2);
  auto y=torch::empty({batch,n,m},x.options());
  auto lists=torch::empty({3,batch},x.options().dtype(torch::kLong));
  std::vector<int64_t> host(3*batch);
  std::vector<void*> a(batch),b(batch),c(batch);
  for(int i=0;i<batch;++i){host[i]=reinterpret_cast<int64_t>(w[i].data_ptr());host[batch+i]=reinterpret_cast<int64_t>(x[i].data_ptr());host[2*batch+i]=reinterpret_cast<int64_t>(y[i].data_ptr());}
  auto stream=at::cuda::getCurrentCUDAStream();
  auto result=cudaMemcpyAsync(lists.data_ptr(),host.data(),host.size()*sizeof(int64_t),cudaMemcpyHostToDevice,stream);
  TORCH_CHECK(result==cudaSuccess,cudaGetErrorString(result));
  auto* list=(void* const*)lists.data_ptr();
  cublasOperation_t op=CUBLAS_OP_N;float alpha=1.f,beta=0.f;
  auto s=cublasGemmGroupedBatchedEx(at::cuda::getCurrentCUDABlasHandle(),&op,&op,
    &m,&n,&k,&alpha,list,CUDA_R_16BF,&k,list+batch,CUDA_R_16BF,&k,&beta,
    (void*const*)(list+2*batch),CUDA_R_16BF,&m,batch,&n,CUBLAS_COMPUTE_32F);
  TORCH_CHECK(s==CUBLAS_STATUS_SUCCESS,"grouped status ",int(s)," m=",m," n=",n," k=",k);
  return {y,x.bmm(w.transpose(1,2))};
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("grouped",&grouped);}
