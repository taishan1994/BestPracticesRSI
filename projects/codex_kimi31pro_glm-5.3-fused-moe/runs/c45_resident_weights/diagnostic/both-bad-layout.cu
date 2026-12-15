#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <mma.h>
using namespace nvcuda;
using BF16=__nv_bfloat16;
__global__ void global_kernel(const __nv_bfloat16*x,const __nv_bfloat16*w,float*out,int width,int reduction){
 int group=blockIdx.y,row0=blockIdx.z*16,actual=min(16,16-row0),feature=blockIdx.x*8*16+(threadIdx.x>>5)*16,lane=threadIdx.x&31;
 if(actual<=0)return;
 __shared__ __nv_bfloat16 a[16][64];__shared__ float res[8][16][16];int warp=threadIdx.x>>5;
 wmma::fragment<wmma::accumulator,16,16,16,float> acc;wmma::fill_fragment(acc,0.f);
 for(int base=0;base<reduction;base+=64){
  for(int i=threadIdx.x;i<16*64;i+=256){int r=i/64,k=i%64;__nv_bfloat16 v=__float2bfloat16(0.f);if(r<actual&&base+k<reduction)v=x[row0*reduction+r*reduction+base+k];a[r][k]=v;}
  __syncthreads();
  if (base==0 && blockIdx.x==0 && blockIdx.y==0 && threadIdx.x==0) {
  }
  for(int k=0;k<64;k+=16){wmma::fragment<wmma::matrix_a,16,16,16,__nv_bfloat16,wmma::row_major>A;wmma::fragment<wmma::matrix_b,16,16,16,__nv_bfloat16,wmma::col_major>B;wmma::load_matrix_sync(A,&a[0][k],64);wmma::load_matrix_sync(B,w+group*width*reduction+feature*reduction+base+k,reduction);if(base==0&&k==0&&lane==0&&blockIdx.x==0&&blockIdx.y==0){for(int j=0;j<8;j++)printf("GLOBAL_B%d=%.8f W=%.8f\n",j,__bfloat162float(B.x[j]),__bfloat162float(w[j]));}wmma::mma_sync(acc,A,B,acc);}
  __syncthreads();
 }
 if(feature<width){wmma::store_matrix_sync(&res[warp][0][0],acc,16,wmma::mem_row_major);__syncthreads();for(int i=lane;i<actual*16;i+=32){int r=i/16,c=i%16;out[(row0+r)*width+feature+c]+=res[warp][r][c];}}
}
__global__ void shared_kernel(const __nv_bfloat16*x,const __nv_bfloat16*w,float*out,int width,int reduction){
 int group=blockIdx.y,feature=blockIdx.x*8*16+(threadIdx.x>>5)*16,lane=threadIdx.x&31,warp=threadIdx.x>>5;
 __shared__ __nv_bfloat16 a[16][64];__shared__ __nv_bfloat16 weights[128][64];__shared__ float res[8][16][16];int row0=blockIdx.z*16,actual=min(16,16-row0);if(actual<=0)return;
 const __nv_bfloat16*ww=w+group*width*reduction+blockIdx.x*128*reduction;
 wmma::fragment<wmma::accumulator,16,16,16,float> acc;wmma::fill_fragment(acc,0.f);
 for(int base=0;base<reduction;base+=64){
  for(int i=threadIdx.x;i<16*64;i+=256){int r=i/64,k=i%64;__nv_bfloat16 v=__float2bfloat16(0.f);if(r<actual&&base+k<reduction)v=x[row0*reduction+r*reduction+base+k];a[r][k]=v;}
  for(int i=threadIdx.x;i<8*16*8;i+=256){int r=i/8,ch=i%8;*(uint4*)&weights[r][ch*8]=*(const uint4*)(ww+r*reduction+ch*8);}
  __syncthreads();
  for(int k=0;k<64;k+=16){wmma::fragment<wmma::matrix_a,16,16,16,__nv_bfloat16,wmma::row_major>A;wmma::fragment<wmma::matrix_b,16,16,16,__nv_bfloat16,wmma::col_major>B;wmma::load_matrix_sync(A,&a[0][k],64);wmma::load_matrix_sync(B,&weights[warp*16][k],64);if(base==0&&k==0&&lane==0&&blockIdx.x==0&&blockIdx.y==0){for(int j=0;j<8;j++)printf("SHARED_B%d=%.8f W=%.8f\n",j,__bfloat162float(B.x[j]),__bfloat162float(weights[0][j]));}wmma::mma_sync(acc,A,B,acc);}
  __syncthreads();
  if(blockIdx.x==0&&blockIdx.y==0&&threadIdx.x==0) for(int j=0;j<16;j++) printf("TW[%d]=%.8f actualW=%.8f x=%.8f\n",j,__bfloat162float(weights[0][j]),__bfloat162float(ww[j]),__bfloat162float(a[0][j]));
 }
 if(feature<width){wmma::store_matrix_sync(&res[warp][0][0],acc,16,wmma::mem_row_major);__syncthreads();for(int i=lane;i<actual*16;i+=32){int r=i/16,c=i%16;out[(row0+r)*width+feature+c]+=res[warp][r][c];}}
  if(blockIdx.x==0&&blockIdx.y==0&&threadIdx.x==0) for(int j=0;j<16;j++) printf("TW[%d]=%.8f actualW=%.8f x=%.8f\n",j,__bfloat162float(weights[0][j]),__bfloat162float(ww[j]),__bfloat162float(a[0][j]));
}
torch::Tensor run(torch::Tensor x,torch::Tensor w,int which){
 TORCH_CHECK(x.size(0)==w.size(0)&&x.size(2)==w.size(2)&&x.size(1)==16,"shape");
 int width=w.size(1),reduction=w.size(2),groups=x.size(0);
 auto y=torch::zeros({groups,16,width},x.options().dtype(torch::kFloat));auto stream=at::cuda::getCurrentCUDAStream();
 dim3 grid((width+127)/128,groups,1);
 for(int g=0;g<groups;g++){
  const BF16*xp=reinterpret_cast<const BF16*>(x.data_ptr())+static_cast<int64_t>(g)*16*reduction;
  const BF16*wp=reinterpret_cast<const BF16*>(w.data_ptr())+static_cast<int64_t>(g)*width*reduction;
  float*yp=y.data_ptr<float>()+static_cast<int64_t>(g)*16*width;
  if(which==0)global_kernel<<<grid,256,0,stream>>>(xp,wp,yp,width,reduction);
  else shared_kernel<<<grid,256,0,stream>>>(xp,wp,yp,width,reduction);
 }
 TORCH_CHECK(cudaPeekAtLastError()==cudaSuccess,"launch");return y;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("run",&run);}
