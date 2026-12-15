#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>

using BF16=__nv_bfloat16;
namespace {
constexpr int ROWS=16;
__global__ __launch_bounds__(256) void row_reuse_kernel(
 const BF16*x,const BF16*w,float*y,int rows,int width,int reduction){
 const int lane=threadIdx.x&31,warp=threadIdx.x>>5,block_row=blockIdx.y*ROWS;
 const int feature=blockIdx.x*8+warp;
 if(feature>=width||block_row>=rows)return;
 const int actual=min(ROWS,rows-block_row);
 float sums[ROWS];
#pragma unroll
 for(int r=0;r<ROWS;r++)sums[r]=0.f;
 const BF16* xb=x+block_row*reduction;
 const BF16*wb=w+feature*reduction;
 uint4 raw=__ldg(reinterpret_cast<const uint4*>(wb+lane*8));
 for(int k=lane*8;k<reduction;k+=32*8){
  const uint4 current=raw;
  if(k+32*8<reduction)raw=__ldg(reinterpret_cast<const uint4*>(wb+k+32*8));
  const __nv_bfloat162 v0=reinterpret_cast<const __nv_bfloat162&>(current.x);
  const __nv_bfloat162 v1=reinterpret_cast<const __nv_bfloat162&>(current.y);
  const __nv_bfloat162 v2=reinterpret_cast<const __nv_bfloat162&>(current.z);
  const __nv_bfloat162 v3=reinterpret_cast<const __nv_bfloat162&>(current.w);
  const float bv[8]={__bfloat162float(v0.x),__bfloat162float(v0.y),__bfloat162float(v1.x),__bfloat162float(v1.y),
                     __bfloat162float(v2.x),__bfloat162float(v2.y),__bfloat162float(v3.x),__bfloat162float(v3.y)};
#pragma unroll
  for(int r=0;r<ROWS;r++){
   if(r>=actual)break;
#pragma unroll
   for(int j=0;j<8;j++)sums[r]+=bv[j]*__bfloat162float(__ldg(xb+(int64_t)r*reduction+k+j));
  }
 }
#pragma unroll
 for(int offset=16;offset>0;offset>>=1){
#pragma unroll
  for(int r=0;r<ROWS;r++)sums[r]+=__shfl_down_sync(0xffffffff,sums[r],offset);
 }
 if(lane==0){
#pragma unroll
  for(int r=0;r<ROWS;r++)if(r<actual)y[(block_row+r)*width+feature]=sums[r];
 }
}
torch::Tensor row_reuse(torch::Tensor x,torch::Tensor w){
 TORCH_CHECK(x.is_cuda()&&x.scalar_type()==torch::kBFloat16&&x.is_contiguous(),"x");
 TORCH_CHECK(w.is_cuda()&&w.scalar_type()==torch::kBFloat16&&w.is_contiguous(),"w");
 TORCH_CHECK(x.dim()==2&&w.dim()==2&&x.size(1)==w.size(1),"shape");
 TORCH_CHECK(x.size(1)%256==0&&w.size(0)%8==0,"alignment");
 auto y=torch::empty({x.size(0),w.size(0)},x.options().dtype(torch::kFloat));
 dim3 grid(w.size(0)/8,(x.size(0)+ROWS-1)/ROWS);
 row_reuse_kernel<<<grid,256,0,at::cuda::getCurrentCUDAStream()>>>(
  (const BF16*)x.data_ptr(),(const BF16*)w.data_ptr(),y.data_ptr<float>(),x.size(0),w.size(0),x.size(1));
 TORCH_CHECK(cudaPeekAtLastError()==cudaSuccess,"C48 probe launch");
 return y;
}
torch::Tensor cublas_gemm(torch::Tensor x,torch::Tensor w){
 TORCH_CHECK(x.is_cuda()&&w.is_cuda()&&x.dtype()==torch::kBFloat16&&x.dtype()==w.dtype()&&x.dim()==2&&w.dim()==2&&x.size(1)==w.size(1)&&x.is_contiguous()&&w.is_contiguous(),"blas input");
 auto y=torch::empty({x.size(0),w.size(0)},x.options());
 cublasHandle_t h=at::cuda::getCurrentCUDABlasHandle();float alpha=1.f,beta=0.f;
 auto rc=cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,w.size(0),x.size(0),x.size(1),&alpha,
  w.data_ptr(),CUDA_R_16BF,x.size(1),x.data_ptr(),CUDA_R_16BF,x.size(1),&beta,y.data_ptr(),CUDA_R_16BF,w.size(0),CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT);
 TORCH_CHECK(rc==CUBLAS_STATUS_SUCCESS,"blas",int(rc));return y;
}
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("row_reuse",&row_reuse);m.def("gemm_blas",&cublas_gemm);}
