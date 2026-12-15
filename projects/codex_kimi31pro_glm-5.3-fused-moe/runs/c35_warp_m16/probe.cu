#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <vector>

namespace {
using BF16=__nv_bfloat16;
constexpr int TILE_M=16, TILE_K=256, WARPS=8;
__global__ __launch_bounds__(WARPS*32)
void warp_m16(const BF16 *const *inputs,const BF16 *const *weights,BF16 *const *outputs,
 const int *rows,int groups,int width,int reduction){
 const int group=blockIdx.y, part=blockIdx.z, row0=part*TILE_M;
 const int valid=min(TILE_M,rows[group]-row0);
 if(valid<=0) return;
 const int feature=blockIdx.x*WARPS+(threadIdx.x>>5),lane=threadIdx.x&31;
 __shared__ float xvals[16][256];
 const BF16* x=inputs[group];
 for(int m=0;m<valid;m++){
  #pragma unroll
  for(int v=0;v<TILE_K/32;v++)xvals[m][lane+v*32]=(lane+v*32<reduction)?__bfloat162float(x[(row0+m)*reduction+lane+v*32]):0.f;
 }
 __syncthreads();
 if(feature>=width) return;
 float acc[TILE_M];
 #pragma unroll
 for(int m=0;m<TILE_M;m++)acc[m]=0.f;
 const BF16 *w=weights[group]+static_cast<int64_t>(feature)*reduction;
 for(int base=0;base<reduction;base+=TILE_K){
  __syncthreads();
  for(int m=0;m<valid;m++){
   #pragma unroll
  for(int v=0;v<TILE_K/32;v++)xvals[m][lane+v*32]=(base+lane+v*32<reduction)?__bfloat162float(x[(row0+m)*reduction+base+lane+v*32]):0.f;
  }
  __syncthreads();
  const uint4 packed= *reinterpret_cast<const uint4*>(w+base+lane*8);
  const BF16 *wv=reinterpret_cast<const BF16*>(&packed);
  #pragma unroll
  for(int v=0;v<8;v++){
   const float w0=__bfloat162float(wv[v]);
   #pragma unroll
 for(int m=0;m<TILE_M;m++)acc[m]+=w0*xvals[m][lane*8+v];
  }
 }
 for(int delta=16;delta>0;delta>>=1)
  for(int m=0;m<TILE_M;m++)acc[m]+=__shfl_down_sync(0xffffffffu,acc[m],delta);
 if(lane!=0) return;
 BF16 *out=outputs[group]+row0*width+feature;
 if(lane==0)for(int m=0;m<valid;m++)out[m*width]=__float2bfloat16(acc[m]);
}
}

torch::Tensor grouped(torch::Tensor x,torch::Tensor weight,int64_t rows_demarc){
 TORCH_CHECK(x.size(1)==weight.size(2) && x.size(0)%rows_demarc==0,"shape");
 TORCH_CHECK(x.dtype()==weight.dtype() && x.scalar_type()==torch::kBFloat16,"BF16 required");
 TORCH_CHECK(rows_demarc>0 && rows_demarc<=16,"prototype supports M<=16");
 const int G=weight.size(0),width=weight.size(1),reduction=weight.size(2);
 TORCH_CHECK(x.numel()==int64_t(G)*rows_demarc*reduction,"x");
 auto y=torch::empty({G,rows_demarc,width},x.options());
 std::vector<int> rows(G,rows_demarc);std::vector<int64_t> pointers(G*3);
 for(int g=0;g<G;g++){
  pointers[g]=reinterpret_cast<int64_t>(x.data_ptr())+static_cast<int64_t>(g)*rows_demarc*reduction*2;
  pointers[G+g]=reinterpret_cast<int64_t>(weight.data_ptr())+static_cast<int64_t>(g)*width*reduction*2;
  pointers[2*G+g]=reinterpret_cast<int64_t>(y.data_ptr())+static_cast<int64_t>(g)*rows_demarc*width*2;
 }
 auto ptrs=torch::empty({G*3},x.options().dtype(torch::kLong));
 auto rs=torch::empty({G},x.options().dtype(torch::kInt));
 auto stream=at::cuda::getCurrentCUDAStream();
 cudaMemcpyAsync(ptrs.data_ptr(),pointers.data(),pointers.size()*8,cudaMemcpyHostToDevice,stream);
 cudaMemcpyAsync(rs.data_ptr(),rows.data(),G*4,cudaMemcpyHostToDevice,stream);
 dim3 grid((width+WARPS-1)/WARPS,G,1);
 warp_m16<<<grid,WARPS*32,0,stream>>>(
  reinterpret_cast<const BF16* const*>(ptrs.data_ptr<int64_t>()),
  reinterpret_cast<const BF16* const*>(ptrs.data_ptr<int64_t>()+G),
  reinterpret_cast<BF16* const*>(ptrs.data_ptr<int64_t>()+2*G),
  rs.data_ptr<int>(),G,width,reduction);
 TORCH_CHECK(cudaPeekAtLastError()==cudaSuccess,"grouped launch");
 return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("grouped",&grouped);}
