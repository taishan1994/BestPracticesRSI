#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <mma.h>
using BF16=__nv_bfloat16; using namespace nvcuda;
__global__ void sum64(const BF16*x,const BF16*w,float*out){
 int lane=threadIdx.x,n0=blockIdx.x;
 __shared__ BF16 a[16][64],b[256];__shared__ float result[16][16];
 wmma::fragment<wmma::accumulator,16,16,16,float> c;
 wmma::fill_fragment(c,0.f);
 for(int i=lane;i<16*64;i+=32)a[i/64][i%64]=x[i];
 for(int i=lane;i<256;i+=32)b[i]=w[(n0*4+0)*256+i];
 __syncthreads();
 for(int kb=0;kb<4;kb++){
  for(int i=lane;i<256;i+=32)b[i]=w[(n0*4+kb)*256+i];
  __syncwarp();
  wmma::fragment<wmma::matrix_a,16,16,16,BF16,wmma::row_major>a_f;
  wmma::fragment<wmma::matrix_b,16,16,16,BF16,wmma::row_major>b_f;
  wmma::load_matrix_sync(a_f,&a[0][kb*16],64);
  wmma::load_matrix_sync(b_f,b,16);
  wmma::mma_sync(c,a_f,b_f,c);
  __syncwarp();
 }
 wmma::store_matrix_sync(result[0],c,16,wmma::mem_row_major);
 __syncthreads();
 for(int i=lane;i<256;i+=32)out[(i/16)*128+n0*16+i%16]=result[i/16][i%16];
}
torch::Tensor run(torch::Tensor x,torch::Tensor w){
 auto out=torch::zeros({16,128},x.options().dtype(torch::kFloat));
 sum64<<<8,32,0,at::cuda::getCurrentCUDAStream()>>>((const BF16*)x.data_ptr(),(const BF16*)w.data_ptr(),out.data_ptr<float>());
 return out;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("run",&run);}
