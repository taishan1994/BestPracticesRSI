#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <mma.h>
using BF16=__nv_bfloat16;
using namespace nvcuda;
namespace {
__global__ void packed_gemm(const BF16*x,const BF16*w,float*out,int width,int reduction,int packed){
 int group=blockIdx.y,feature=blockIdx.x*128+(threadIdx.x>>5)*16,lane=threadIdx.x&31,warp=threadIdx.x>>5;
 __shared__ BF16 a[16][64];__shared__ float results[8][16][16];
 wmma::fragment<wmma::accumulator,16,16,16,float> acc;wmma::fill_fragment(acc,0.f);
 for(int base=0;base<reduction;base+=64){
  for(int i=threadIdx.x;i<1024;i+=256){int r=i/64,k=i%64;a[r][k]=x[group*16*reduction+r*reduction+base+k];}
  __syncthreads();
  // Packed [feature-block,K-block,k,n]: 256 BF16 per n16-block and
  // 128 BF16 per k16-fragment. The packed row-major ldm is n=16.
  const BF16*pack=w+group*width*reduction+blockIdx.x*128*reduction+base*32+warp*256;
  for(int kk=0;kk<64;kk+=16){
   wmma::fragment<wmma::matrix_a,16,16,16,BF16,wmma::row_major>A;
   wmma::load_matrix_sync(A,&a[0][kk],64);
   if(packed){
    wmma::fragment<wmma::matrix_b,16,16,16,BF16,wmma::row_major>B;
    wmma::load_matrix_sync(B,pack+kk*16,16);
    if(lane==0){
     printf("W%d K%d raw=%g %g %g %g frag=",warp,kk,__bfloat162float(*(pack+kk*16)),__bfloat162float(*(pack+kk*16+1)),__bfloat162float(*(pack+kk*16+128)),__bfloat162float(*(pack+kk*16+129)));
     for(int j=0;j<8;j++)printf("%g ",__bfloat162float(B.x[j]));printf("\n");
    }
    wmma::mma_sync(acc,A,B,acc);
   }else{
    wmma::fragment<wmma::matrix_b,16,16,16,BF16,wmma::col_major>B;
    const BF16*natural=w+group*width*reduction+blockIdx.x*128*reduction+warp*16*reduction;
    wmma::load_matrix_sync(B,natural+base+kk,reduction);
    wmma::mma_sync(acc,A,B,acc);
   }
  }
  __syncthreads();
 }
 if(feature<width){wmma::store_matrix_sync(&results[warp][0][0],acc,16,wmma::mem_row_major);__syncthreads();for(int i=lane;i<16*16;i+=32){int r=i/16,c=i%16;out[(group*16+r)*width+feature+c]=results[warp][r][c];}
 }
}
}
torch::Tensor run(torch::Tensor x,torch::Tensor w,int64_t width_t,int64_t reduction_t,int64_t packed){
 int N=width_t,K=reduction_t; TORCH_CHECK(x.dim()==3&&x.size(0)==w.size(0)&&x.size(1)==16&&x.size(2)==K,"input shape"); TORCH_CHECK(w.numel()==x.size(0)*N*K,"packed shape");
 int G=w.size(0);
 auto out=torch::zeros({G,16,N},x.options().dtype(torch::kFloat));
 packed_gemm<<<dim3((N+127)/128,G),256,0,at::cuda::getCurrentCUDAStream()>>>((const BF16*)x.data_ptr(),(const BF16*)w.data_ptr(),out.data_ptr<float>(),N,K,packed);
 TORCH_CHECK(cudaPeekAtLastError()==cudaSuccess,"launch");return out;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("run",&run);}
