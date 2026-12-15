#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublas_v2.h>
#include <vector>
__global__ void lists(const int64_t*x,const int64_t*w,int64_t*y,int64_t*out,int n,int m,int k){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<n){out[i]=w[i]+(int64_t)m*k/2;out[n+i]=x[i]+k/2;out[2*n+i]=y[i];}
}
torch::Tensor probe(torch::Tensor x,torch::Tensor w,torch::Tensor y,bool device){
 int b=w.size(0),m=w.size(1),k=w.size(2),l=1;
 std::vector<void*>a(b),bb(b),c(b);
 auto options=x.options().dtype(torch::kLong);
 auto pointers=torch::empty({3,b},options);
 if(device){
  auto xa=x.contiguous().view(torch::kLong),wa=w.contiguous().view(torch::kLong),ya=y.contiguous().view(torch::kLong);
  lists<<<(b+255)/256,256,0,at::cuda::getCurrentCUDAStream()>>>((const int64_t*)x.data_ptr(),(const int64_t*)w.data_ptr(),(int64_t*)y.data_ptr(),pointers.data_ptr<int64_t>(),b,m,k);
  a[0]=pointers.data_ptr();bb[0]=a[0];c[0]=a[0];
 }
 else for(int i=0;i<b;++i){a[i]=(char*)w[i].data_ptr();bb[i]=(char*)x[i].data_ptr();c[i]=y[i].data_ptr();}
 cublasOperation_t op=CUBLAS_OP_N;float alpha=1,beta=0;int sizes=1;
 auto status=cublasGemmGroupedBatchedEx(at::cuda::getCurrentCUDABlasHandle(),&op,&op,&m,&l,&k,&alpha,
  (const void* const*)a[0],CUDA_R_16BF,&k,(const void* const*)bb[0],CUDA_R_16BF,&k,&beta,
  (void* const*)c[0],CUDA_R_16BF,&m,b,&sizes,CUBLAS_COMPUTE_32F);
 TORCH_CHECK(status==CUBLAS_STATUS_SUCCESS,"status=",int(status));
 return y;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("probe",&probe);}
