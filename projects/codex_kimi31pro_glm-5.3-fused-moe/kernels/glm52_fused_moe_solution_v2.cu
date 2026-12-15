#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
namespace {
using BF16=__nv_bfloat16;
constexpr int H=4096,I=2048,NTHREADS=256;
inline int blocks(int64_t n){return (n+NTHREADS-1)/NTHREADS;}
__global__ void gather_ordered(const BF16*x,const int*r,BF16*y,int64_t n){
 int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;
 if(i<n){int64_t row=i/H;int token=r[row]/8;int col=i%H;y[i]=x[(int64_t)token*H+col];}
}
__global__ void silu_mul(const BF16*g,BF16*h,int64_t n){
 int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;
 if(i<n){int64_t row=i/I,col=i%I;float a=__bfloat162float(__ldg(g+row*2*I+col));float u=__bfloat162float(__ldg(g+row*2*I+I+col));h[i]=__float2bfloat16(a/(1.f+expf(-a))*u);}
}
__global__ void init_shared(const BF16*y,float*out,int64_t n){
 int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=__bfloat162float(y[i]);
}
// One row is the original token-expert pair, so there is no second routing permute.
__global__ void reduce_weighted(const BF16*y,const int*route,const BF16*wt,float*acc,int64_t n){
 int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;if(i<n){int p=route[i/H];atomicAdd(acc+(p/8)*H+i%H,__bfloat162float(y[i])*__bfloat162float(wt[p]));}
}
__global__ void finish(const float*acc,BF16*out,int64_t n){int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=__float2bfloat16(acc[i]);}
}
torch::Tensor gather(torch::Tensor x,torch::Tensor routes){auto y=torch::empty({routes.numel(),H},x.options());gather_ordered<<<blocks(y.numel()),NTHREADS,0,at::cuda::getCurrentCUDAStream()>>>((const BF16*)x.data_ptr(),routes.data_ptr<int>(),(BF16*)y.data_ptr(),y.numel());return y;}
torch::Tensor activation(torch::Tensor g){auto h=torch::empty({g.size(0),I},g.options());silu_mul<<<blocks(h.numel()),NTHREADS,0,at::cuda::getCurrentCUDAStream()>>>((const BF16*)g.data_ptr(),(BF16*)h.data_ptr(),h.numel());return h;}
torch::Tensor init(torch::Tensor y){auto acc=torch::empty_like(y,y.options().dtype(torch::kFloat));init_shared<<<blocks(y.numel()),NTHREADS,0,at::cuda::getCurrentCUDAStream()>>>((const BF16*)y.data_ptr(),acc.data_ptr<float>(),y.numel());return acc;}
torch::Tensor reduce_then_finish(torch::Tensor y,torch::Tensor routes,torch::Tensor wt,torch::Tensor acc){reduce_weighted<<<blocks(y.numel()),NTHREADS,0,at::cuda::getCurrentCUDAStream()>>>((const BF16*)y.data_ptr(),routes.data_ptr<int>(),(const BF16*)wt.data_ptr(),acc.data_ptr<float>(),y.numel());return acc;}
torch::Tensor finish_tensor(torch::Tensor acc){auto out=torch::empty_like(acc,acc.options().dtype(torch::kBFloat16));finish<<<blocks(acc.numel()),NTHREADS,0,at::cuda::getCurrentCUDAStream()>>>(acc.data_ptr<float>(),(BF16*)out.data_ptr(),acc.numel());return out;}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("gather",&gather);m.def("activate",&activation);m.def("init_shared",&init);m.def("routed_reduce",&reduce_then_finish);m.def("to_bf16",&finish_tensor);}
