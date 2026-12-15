// Original custom CUDA path for GLM-5.3 Fused MoE. No other-model traces.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>

namespace {
constexpr int H=4096, I=2048, THREADS=256;
inline int blocks(int64_t n){return (n+THREADS-1)/THREADS;}
__global__ void gather_bf16(const __nv_bfloat16*x,const int*r,__nv_bfloat16*y,int k,int64_t n){
  int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n) y[i]=__ldg(x+r[i/H]/k*H+i%H);
}
__global__ void silu_mul(const __nv_bfloat16*g,__nv_bfloat16*h,int64_t n){
  int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n){int64_t row=i/I,j=i%I;float a=__bfloat162float(__ldg(g+row*2*I+j));float u=__bfloat162float(__ldg(g+row*2*I+I+j));h[i]=__float2bfloat16(a/(1.0f+expf(-a))*u);}
}
__global__ void copy_shared(const __nv_bfloat16*y,float*acc,int64_t n){int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;if(i<n)acc[i]=__bfloat162float(y[i]);}
__global__ void add_shared(const __nv_bfloat16*y,float*acc,int64_t n){int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;if(i<n)acc[i]+=__bfloat162float(y[i]);}
__global__ void reduce_routed(const __nv_bfloat16*y,const int*r,const __nv_bfloat16*w,float*acc,int k,int64_t n){
  int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;
  if(i<n){int p=r[i/H];atomicAdd(acc+p/k*H+i%H,__bfloat162float(y[i])*__bfloat162float(__ldg(w+p)));}
}
__global__ void bf16_output(const float*acc,__nv_bfloat16*out,int64_t n){int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=__float2bfloat16(acc[i]);}
}

torch::Tensor gather(torch::Tensor x,torch::Tensor routes){
  auto y=torch::empty({routes.numel(),x.size(1)},x.options());
  auto stream=at::cuda::getCurrentCUDAStream();int64_t n=y.numel(),k=routes.numel()/x.size(0);
  gather_bf16<<<blocks(n),THREADS,0,stream>>>((const __nv_bfloat16*)x.data_ptr(),routes.data_ptr<int>(),(__nv_bfloat16*)y.data_ptr(),k,n);
  return y;
}

torch::Tensor activate(torch::Tensor gate_up){
  auto h=torch::empty({gate_up.size(0),I},gate_up.options());
  silu_mul<<<blocks(h.numel()),THREADS,0,at::cuda::getCurrentCUDAStream()>>>((const __nv_bfloat16*)gate_up.data_ptr(),(__nv_bfloat16*)h.data_ptr(),h.numel());return h;
}

torch::Tensor init_shared(torch::Tensor y,torch::Tensor acc,bool first){
  auto n=y.numel();
  if(first) copy_shared<<<blocks(n),THREADS,0,at::cuda::getCurrentCUDAStream()>>>((const __nv_bfloat16*)y.data_ptr(),acc.data_ptr<float>(),n);
  else add_shared<<<blocks(n),THREADS,0,at::cuda::getCurrentCUDAStream()>>>((const __nv_bfloat16*)y.data_ptr(),acc.data_ptr<float>(),n);
  return acc;
}

torch::Tensor routed_reduce(torch::Tensor y,torch::Tensor routes,torch::Tensor weights,torch::Tensor acc){
  int64_t k=weights.numel()/acc.size(0),n=y.numel();
  reduce_routed<<<blocks(n),THREADS,0,at::cuda::getCurrentCUDAStream()>>>((const __nv_bfloat16*)y.data_ptr(),routes.data_ptr<int>(),(const __nv_bfloat16*)weights.data_ptr(),acc.data_ptr<float>(),k,n);
  return acc;
}

torch::Tensor to_bf16(torch::Tensor acc){
  auto out=torch::empty(acc.sizes(),acc.options().dtype(torch::kBFloat16));
  bf16_output<<<blocks(acc.numel()),THREADS,0,at::cuda::getCurrentCUDAStream()>>>(acc.data_ptr<float>(),(__nv_bfloat16*)out.data_ptr(),acc.numel());return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){
  m.def("gather",&gather);m.def("activate",&activate);m.def("init_shared",&init_shared);m.def("routed_reduce",&routed_reduce);m.def("to_bf16",&to_bf16);
}
