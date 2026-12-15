#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <vector>
using BF16=__nv_bfloat16;
using namespace nvcuda;
namespace {
template<int WARPS>
__global__ void fixed_kernel(const BF16*x,const BF16*w,float*out,int width,int reduction){
 int g=blockIdx.y,f0=blockIdx.x*WARPS*16+(threadIdx.x>>5)*16,lane=threadIdx.x&31,warp=threadIdx.x>>5;
 __shared__ BF16 A[16][64],WT[64][128];__shared__ float R[WARPS][16][16];
 wmma::fragment<wmma::accumulator,16,16,16,float>C;wmma::fill_fragment(C,0.f);
 for(int base=0;base<reduction;base+=64){
  for(int i=threadIdx.x;i<16*64;i+=256){int r=i/64,k=i%64;A[r][k]=x[g*16*reduction+r*reduction+base+k];}
  for(int i=threadIdx.x;i<64*128;i+=256){int k=i/128,f=i%128;reinterpret_cast<uint16_t*>(WT)[i]=reinterpret_cast<const uint16_t*>(w+g*width*reduction+f*reduction+base+k);}
  __syncthreads();
  for(int k=0;k<64;k+=16){
   wmma::fragment<wmma::matrix_a,16,16,16,BF16,wmma::row_major>Afrag;
   wmma::fragment<wmma::matrix_b,16,16,16,BF16,wmma::row_major>Bfrag;
   wmma::load_matrix_sync(Afrag,&A[0][k],64);wmma::load_matrix_sync(Bfrag,&WT[k][warp*16],128);wmma::mma_sync(C,Afrag,Bfrag,C);
  }
  __syncthreads();
 }
 if(f0<width){wmma::store_matrix_sync(&R[warp][0][0],C,16,wmma::mem_row_major);__syncthreads();for(int i=lane;i<16*16;i+=32){int r=i/16,k=i%16;out[(g*16+r)*width+f0+k]=R[warp][r][k];}
 }
}
}
torch::Tensor group(torch::Tensor x,torch::Tensor w){
 int G=x.size(0),N=w.size(1),K=x.size(2);auto out=torch::zeros({G,16,N},x.options().dtype(torch::kFloat));
 TORCH_CHECK(x.size(1)==16&&x.size(2)==w.size(2),"shape");
 fixed_kernel<8><<<dim3((N+127)/128,G),256,0,at::cuda::getCurrentCUDAStream()>>>((const BF16*)x.data_ptr(),(const BF16*)w.data_ptr(),out.data_ptr<float>(),N,K);
 TORCH_CHECK(cudaPeekAtLastError()==cudaSuccess,"launch");return out;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("group",&group);}
