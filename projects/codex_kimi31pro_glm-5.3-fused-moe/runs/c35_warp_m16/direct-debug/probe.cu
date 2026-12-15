#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>

__global__ void dot_kernel(const __nv_bfloat16*x,const __nv_bfloat16*w,float*y,int n){
 int lane=threadIdx.x;
 float acc=0.f;
 for(int k=lane;k<n;k+=32)acc+=__bfloat162float(x[k])*__bfloat162float(w[k]);
 __syncwarp();
 for(int d=16;d>0;d>>=1)acc+=__shfl_down_sync(0xffffffff,acc,d);
 if(lane==0)y[0]=acc;
}

void direct_dot(torch::Tensor x,torch::Tensor w,torch::Tensor y){
 dot_kernel<<<1,32,0,at::cuda::getCurrentCUDAStream()>>>(
  reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
  reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()),
  reinterpret_cast<float*>(y.data_ptr()),x.size(0));
 TORCH_CHECK(cudaPeekAtLastError()==cudaSuccess,"dot kernel");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("dot",&direct_dot);}
