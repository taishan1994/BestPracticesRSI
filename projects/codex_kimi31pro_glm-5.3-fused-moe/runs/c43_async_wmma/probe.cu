#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <mma.h>
#include <vector>
using namespace nvcuda;

namespace {
constexpr int WARPS=8;
__global__ __launch_bounds__(WARPS*32)
void wmma_group(const __nv_bfloat16*const*xp,const __nv_bfloat16*const*w,
 float*const*out,const int*rows,int width,int reduction){
 const int group=blockIdx.y,row0=blockIdx.z*16;
 const int actual=min(16,rows[group]-row0);if(actual<=0)return;
 const int feature0=blockIdx.x*WARPS*16+(threadIdx.x/32)*16;
 const int lane=threadIdx.x&31,warp=threadIdx.x/32;
 __shared__ __nv_bfloat16 activations[16][64],weights[WARPS*16][64];
 __shared__ float results[WARPS][16][16];
 const __nv_bfloat16*x=xp[group]+row0*reduction;
 wmma::fragment<wmma::accumulator,16,16,16,float>acc;wmma::fill_fragment(acc,0.f);
 for(int base=0;base<reduction;base+=64){
  for(int i=threadIdx.x;i<16*64;i+=WARPS*32){int r=i/64,k=i%64;
   __nv_bfloat16 value=__float2bfloat16(0.f);
   if(r<actual&&base+k<reduction)value=x[r*reduction+base+k];
   activations[r][k]=value;
  }
  const __nv_bfloat16*wg=w[group]+blockIdx.x*WARPS*16*reduction+base;
  for(int i=threadIdx.x;i<WARPS*16*8;i+=WARPS*32){
   int r=i/8,c=i%8;*reinterpret_cast<uint4*>(&weights[r][c*8])=*reinterpret_cast<const uint4*>(wg+r*reduction+c*8);
  }
  __syncthreads();
  for(int k=0;k<64;k+=16){
   wmma::fragment<wmma::matrix_a,16,16,16,__nv_bfloat16,wmma::row_major>a;
   wmma::fragment<wmma::matrix_b,16,16,16,__nv_bfloat16,wmma::col_major>b;
   wmma::load_matrix_sync(a,&activations[0][k],64);
   wmma::load_matrix_sync(b,&weights[warp*16][k],64);
   wmma::mma_sync(acc,a,b,acc);
  }
  __syncthreads();
 }
 if(feature0<width){
  wmma::store_matrix_sync(&results[warp][0][0],acc,16,wmma::mem_row_major);__syncthreads();
  for(int i=lane;i<actual*16;i+=32){int r=i/16,c=i%16;if(feature0+c<width)out[group][(row0+r)*width+feature0+c]=results[warp][r][c];}
 }
 (void)lane;
}

torch::Tensor group(torch::Tensor x,torch::Tensor w,int64_t rows){
 TORCH_CHECK(x.dim()==3&&w.dim()==3&&w.size(0)==x.size(0)&&w.size(2)==x.size(2)&&rows>0&&rows<=16,"shapes");
 TORCH_CHECK(x.scalar_type()==torch::kBFloat16&&w.scalar_type()==torch::kBFloat16,"bf16");
 const int G=w.size(0),width=w.size(1),reduction=w.size(2);
 TORCH_CHECK(rows==x.size(1),"rows");
 auto y=torch::empty({G,x.size(1),width},x.options().dtype(torch::kFloat));
 std::vector<int64_t> meta(3*G);std::vector<int> row_counts(G,rows);
 for(int g=0;g<G;g++){
  meta[g]=reinterpret_cast<int64_t>(x.data_ptr())+static_cast<int64_t>(g)*rows*reduction*2;
  meta[G+g]=reinterpret_cast<int64_t>(w.data_ptr())+static_cast<int64_t>(g)*width*reduction*2;
  meta[2*G+g]=reinterpret_cast<int64_t>(y.data_ptr())+static_cast<int64_t>(g)*rows*width*4;
 }
 auto ptrs=torch::empty({3*G},x.options().dtype(torch::kLong));
 auto counts=torch::empty({G},x.options().dtype(torch::kInt));
 auto stream=at::cuda::getCurrentCUDAStream();
 cudaMemcpyAsync(ptrs.data_ptr(),meta.data(),meta.size()*8,cudaMemcpyHostToDevice,stream);
 cudaMemcpyAsync(counts.data_ptr(),row_counts.data(),G*sizeof(int),cudaMemcpyHostToDevice,stream);
 dim3 grid((width+WARPS*16-1)/(WARPS*16),G,1);
 wmma_group<<<grid,WARPS*32,0,stream>>>(
  reinterpret_cast<const __nv_bfloat16*const*>(ptrs.data_ptr<int64_t>()),
  reinterpret_cast<const __nv_bfloat16*const*>(ptrs.data_ptr<int64_t>()+G),
  reinterpret_cast<float*const*>(ptrs.data_ptr<int64_t>()+2*G),counts.data_ptr<int>(),width,reduction);
 TORCH_CHECK(cudaPeekAtLastError()==cudaSuccess,"WMMA launch");
 return y;
}
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("group",&group);}
