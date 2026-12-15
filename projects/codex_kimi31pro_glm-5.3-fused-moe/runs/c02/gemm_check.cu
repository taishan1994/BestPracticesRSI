#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublas_v2.h>
#include <vector>
#include <cstdio>
void success(cublasStatus_t s,const char*msg){TORCH_CHECK(s==CUBLAS_STATUS_SUCCESS,msg," status=",int(s)," cuda=",cudaGetErrorString(cudaGetLastError()));}
std::vector<torch::Tensor>gemm(torch::Tensor x,torch::Tensor token_weights,int64_t batch){
auto y=torch::empty({4096,4096},x.options());auto ptr=torch::empty({3},x.options().dtype(torch::kLong));
int64_t raw[3]={(int64_t)x.data_ptr(),(int64_t)token_weights.data_ptr(),(int64_t)y.data_ptr()};auto st=at::cuda::getCurrentCUDAStream();
cudaMemcpyAsync(ptr.data_ptr(),raw,sizeof(raw),cudaMemcpyHostToDevice,st);
cublasOperation_t aop=CUBLAS_OP_T,bop=CUBLAS_OP_N;float a=1,b=0;int m=4096,n=1,k=4096,gc=1,gs=1;
for(int no=0;no<1;no++){
 auto status=cublasGemmGroupedBatchedEx(at::cuda::getCurrentCUDABlasHandle(),&aop,&bop,&m,&n,&k,&a,(const void*const*)ptr.data_ptr(),CUDA_R_16BF,&k,(const void*const*)(ptr.data_ptr<int64_t>()+1),CUDA_R_16BF,&k,&b,(void*const*)(ptr.data_ptr<int64_t>()+2),CUDA_R_16BF,&m,gc,&gs,CUBLAS_COMPUTE_32F);
 success(status, "group gemm");
}
cuda_ok(cudaStreamSynchronize);
return {y};
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("gemm",&gemm);}
