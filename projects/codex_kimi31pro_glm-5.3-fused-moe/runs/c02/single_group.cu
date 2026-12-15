#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublas_v2.h>
using F=__nv_bfloat16;
__global__ void fill_dims(int*d,int n,int M,int N,int K){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){d[i]=M;d[n+i]=N;d[2*n+i]=K;d[3*n+i]=K;d[4*n+i]=K;d[5*n+i]=M;}}
__global__ void fill_ptrs(const F*w,const F*x,F*y,int n,int M,int K){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<n){((int64_t*)w)[i]=(int64_t)w;((int64_t*)x)[i]=(int64_t)x;((int64_t*)y)[i]=(int64_t)y;}}
std::vector<torch::Tensor>single(torch::Tensor x,torch::Tensor w,int64_t aop,int64_t bop,int64_t dtype){
 int M=w.size(0),N=x.size(0),K=w.size(1);auto y=torch::empty({N,M},x.options());auto d=torch::empty({6},x.options().dtype(torch::kInt));
 std::vector<cublasOperation_t> ops={CUBLAS_OP_N,CUBLAS_OP_N};
 auto handle=at::cuda::getCurrentCUDABlasHandle();bset:;
 std::vector<const void*> a={w.data_ptr()},b={x.data_ptr()};void*yy[]={y.data_ptr()};
 int gx=1;float al=1.f,be=0.f;
 auto s=cublasGemmGroupedBatchedEx(handle,&ops[0],&ops[1],&M,&N,&K,&al,a.data(),CUDA_R_16BF,&K,b.data(),CUDA_R_16BF,&K,&be,(void**)yy,CUDA_R_16BF,&M,1,&gx,CUBLAS_COMPUTE_32F);
 TORCH_CHECK(s==CUBLAS_STATUS_SUCCESS,int(s));
 return {y};
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("single",&single);}
