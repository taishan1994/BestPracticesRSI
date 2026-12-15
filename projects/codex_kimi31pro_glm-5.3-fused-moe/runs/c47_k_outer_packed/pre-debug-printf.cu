#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cutlass/gemm/gemm.h>
#include <cutlass/gemm/kernel/default_gemm_grouped.h>
#include <cutlass/gemm/device/gemm_grouped.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cuda_bf16.h>
#include <mma.h>
using namespace nvcuda;
#include <cublas_v2.h>
#include <vector>
#include <cstdint>

namespace {
using BF16=__nv_bfloat16;
using Element=cutlass::bfloat16_t;
using Row=cutlass::layout::RowMajor;
using Col=cutlass::layout::ColumnMajor;
constexpr int E=256,H=4096,I=2048,K=8;
using OutputOp=cutlass::epilogue::thread::LinearCombination<Element,8,float,float>;
using Kernel=typename cutlass::gemm::kernel::DefaultGemmGrouped<
 Element,Row,cutlass::ComplexTransform::kNone,8,
 Element,Col,cutlass::ComplexTransform::kNone,8,
 Element,Row,float,cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,
 cutlass::gemm::GemmShape<128,64,32>,cutlass::gemm::GemmShape<32,32,32>,cutlass::gemm::GemmShape<16,8,16>,
 OutputOp,cutlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle,4,
 cutlass::gemm::kernel::GroupScheduleMode::kDeviceOnly>::GemmKernel;
using Group64=cutlass::gemm::device::GemmGrouped<Kernel>;
using Gemm64x64=cutlass::gemm::GemmShape<64,64,32>;
using Gemm128x64=cutlass::gemm::GemmShape<128,64,32>;
using Warp32x32=cutlass::gemm::GemmShape<32,32,32>;

inline void cuda_ok(cudaError_t s,const char*where){TORCH_CHECK(s==cudaSuccess,where,": ",cudaGetErrorString(s));}
__global__ __launch_bounds__(256) void gather_order(const BF16*x,const int*routes,BF16*y,int64_t rows){
 int64_t r=blockIdx.x,t=threadIdx.x;
 for(int j=t*8;j<H;j+=2048)*reinterpret_cast<uint4*>(y+r*H+j)=*reinterpret_cast<const uint4*>(x+(routes[r]/K)*H+j);
}
__global__ __launch_bounds__(256) void silu_mul(const BF16*gu,BF16*h,int64_t n){
 int64_t i=(int64_t)blockIdx.x*256+threadIdx.x;
 if(i<n){int64_t row=i/I,col=i%I;float a=__bfloat162float(__ldg(gu+row*2*I+col)),u=__bfloat162float(__ldg(gu+row*2*I+I+col));h[i]=__float2bfloat16(a/(1.f+expf(-a))*u);}
}
__global__ __launch_bounds__(256) void fp32_accumulate(const BF16*shared,float*out,int64_t n){int64_t i=(int64_t)blockIdx.x*256+threadIdx.x;if(i<n)out[i]=__bfloat162float(shared[i]);}
__global__ __launch_bounds__(256) void routed_accumulate(const BF16*y,const int*route,const BF16*w,float*out,int64_t n){
 int64_t i=(int64_t)blockIdx.x*256+threadIdx.x;
 if(i<n){int p=route[i/H];atomicAdd(out+p/K*H+i%H,__bfloat162float(y[i])*__bfloat162float(__ldg(w+p)));}
}
__global__ __launch_bounds__(256) void cast_to_bf16(const float*x,BF16*y,int64_t n){int64_t i=(int64_t)blockIdx.x*256+threadIdx.x;if(i<n)y[i]=__float2bfloat16(x[i]);}


namespace decode_c40 {
constexpr int DECODE_SLOTS=9;
constexpr int SLOTS=DECODE_SLOTS;
using BF16=__nv_bfloat16;
__device__ inline float decode_warp_sum(float a){
#pragma unroll
 for(int d=16;d>0;d>>=1)a+=__shfl_down_sync(0xffffffffu,a,d);
 return a;
}
__global__ __launch_bounds__(256)
void gate_up_kernel(const BF16* x, const BF16* wr, const BF16* ws,
                    const int64_t* ids, BF16* output) {
    const int output_index = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (output_index >= SLOTS * 2 * I) return;
    const int slot = output_index / (2 * I);
    const int column = output_index % (2 * I);
    const int expert = slot < 8 ? static_cast<int>(ids[slot]) : 0;
    const BF16* w = (slot < 8 ? wr + static_cast<int64_t>(expert) * 2 * I * H : ws)
                    + static_cast<int64_t>(column) * H;
    float sum = 0.0f;
    // Coalesced pairs: one warp reads one [K=4096] row of the selected weight.
    for (int k = lane * 2; k < H; k += 64) {
        const __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(w + k);
        sum += __bfloat162float(v.x) * __bfloat162float(x[k]);
        sum += __bfloat162float(v.y) * __bfloat162float(x[k + 1]);
    }
    sum = decode_warp_sum(sum);
    if (lane == 0) output[slot * 2 * I + column] = __float2bfloat16(sum);
}

__global__ __launch_bounds__(256)
void swiglu_kernel(const BF16* gu, BF16* out) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= SLOTS * I) return;
    const int slot = n / I;
    const int j = n % I;
    const float g = __bfloat162float(gu[slot * 2 * I + j]);
    const float u = __bfloat162float(gu[slot * 2 * I + I + j]);
    out[n] = __float2bfloat16(g / (1.0f + expf(-g)) * u);
}

// Each block is one selected expert (eight routed slots plus the shared slot).
// Each warp computes a hidden output row and adds it with FP32 arithmetic.
__global__ __launch_bounds__(256)
void down_and_reduce_kernel(const BF16* hidden, const BF16* wr, const BF16* ws,
                            const int64_t* ids, const BF16* rw, float* acc) {
    const int slot = blockIdx.y;
    const int expert = slot < 8 ? static_cast<int>(ids[slot]) : 0;
    const BF16* w0 = slot < 8 ? wr + static_cast<int64_t>(expert) * H * I : ws;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const float factor = slot < 8 ? __bfloat162float(rw[slot]) : 1.0f;
    const int row = blockIdx.x * 8 + warp;
    float sum = 0.0f;
    const BF16* w = w0 + static_cast<int64_t>(row) * I;
    const BF16* h = hidden + slot * I;
    for (int k = lane * 2; k < I; k += 64) {
            const __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(w + k);
            sum += __bfloat162float(v.x) * __bfloat162float(h[k]);
            sum += __bfloat162float(v.y) * __bfloat162float(h[k + 1]);
        }
        sum = decode_warp_sum(sum);
        if (lane == 0) atomicAdd(acc + row, sum * factor);
}

__global__ void decode_finish(const float* acc,BF16* out){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i<H)out[i]=__float2bfloat16(acc[i]);
}
torch::Tensor decode(torch::Tensor x,torch::Tensor ids,torch::Tensor weights,
 torch::Tensor w1r,torch::Tensor w2r,torch::Tensor w1s,torch::Tensor w2s){
 TORCH_CHECK(x.is_cuda()&&x.is_contiguous()&&x.dtype()==torch::kBFloat16&&x.dim()==2&&x.size(0)==1&&x.size(1)==H,"decode shape");
 TORCH_CHECK(ids.is_cuda()&&ids.is_contiguous()&&ids.scalar_type()==torch::kLong&&ids.numel()==K,"route shape");
 TORCH_CHECK(weights.is_cuda()&&weights.is_contiguous()&&weights.dtype()==torch::kBFloat16&&weights.numel()==K,"weight shape");
 auto stream=at::cuda::getCurrentCUDAStream();auto opts=x.options();
 auto gu=torch::empty({DECODE_SLOTS*2*I},opts),hidden=torch::empty({DECODE_SLOTS*I},opts);
 auto acc=torch::empty({H},opts.dtype(torch::kFloat)),out=torch::empty({1,H},opts);
 auto route=ids.data_ptr<int64_t>();
 const BF16*xp=(const BF16*)x.data_ptr(),*w1=(const BF16*)w1r.data_ptr(),*w2=(const BF16*)w2r.data_ptr();
 const BF16*ws1=(const BF16*)w1s.data_ptr(),*ws2=(const BF16*)w2s.data_ptr();const BF16*factor=(const BF16*)weights.data_ptr();
 gate_up_kernel<<<DECODE_SLOTS*2*I/8,256,0,stream>>>(xp,w1,ws1,route,(BF16*)gu.data_ptr());
 swiglu_kernel<<<DECODE_SLOTS*I/256,256,0,stream>>>((const BF16*)gu.data_ptr(),(BF16*)hidden.data_ptr());
 cuda_ok(cudaMemsetAsync(acc.data_ptr(),0,H*sizeof(float),stream),"decode clear");
 dim3 grid(H/8,DECODE_SLOTS);
 down_and_reduce_kernel<<<grid,256,0,stream>>>((const BF16*)hidden.data_ptr(),w2,ws2,route,factor,acc.data_ptr<float>());
 decode_finish<<<H/256,256,0,stream>>>(acc.data_ptr<float>(),(BF16*)out.data_ptr());
 cuda_ok(cudaPeekAtLastError(),"decode launch");return out;
}
} // namespace decode_c40


// C47: each warp owns one 16-feature block; it carries FP32 accumulators
// over K64 chunks before BF16. In this first functional stage all rows share
// each staged B tile but only the active row fragment participates.
// The row->K control ordering below keeps mcount<=blockDim.y result registers
// live while reusing one staged B tile; output is one row per lane.
__global__ __launch_bounds__(256)
void resident_k_outer(const BF16*const*xp,const BF16*const*w,BF16*const*out,
                      const int*rows,int width,int reduction){
 const int group=blockIdx.y, mcount=rows[group];
 const int lane=threadIdx.x&31, warp=threadIdx.x>>5, warp_id=warp;
 const int feature0=blockIdx.x*128+warp*16;
 if(!mcount || feature0>=width) return;
 __shared__ BF16 activation[16][64];
 __shared__ BF16 weights[64][128];
 __shared__ float result[8][16][16];
 const BF16*x=xp[group]; BF16*y=out[group];
 wmma::fragment<wmma::accumulator,16,16,16,float> acc;
 wmma::fill_fragment(acc,0.f);
 for(int row0=0;row0<mcount;row0+=16){
  const int actual=min(16,mcount-row0);
  wmma::fill_fragment(acc,0.f);
  for(int base=0;base<reduction;base+=64){
   __syncthreads();
   for(int i=threadIdx.x;i<128*64;i+=256)
    weights[i/128][i%128]=__float2bfloat16(0.f);
   const BF16*raw=w[group]+blockIdx.x*128*reduction+base;
   for(int i=threadIdx.x;i<128*64;i+=256){
    const int kk=i/128,f=i%128;
    const int output_feature=blockIdx.x*128+f;
    BF16 v=__float2bfloat16(0.f);
    if(output_feature<width&&base+kk<reduction)
     v=__ldg(raw+f*reduction+kk);
    weights[kk][f]=v;
    if(blockIdx.x==1&&warp==0&&lane==0&&f<3&&((kk&15)==0)){
     printf("qstage base=%d ik=%d if=%d f=%d k=%d addr=%lld v=%g raw=%g\n",base,kk,f,output_feature,base+kk,(long long)(raw+f*reduction+kk-w[group]),__bfloat162float(v),__bfloat162float(raw[f*reduction+kk]));
    }
   }
   for(int i=threadIdx.x;i<1024;i+=256){
    const int r=i/64,k=i%64; BF16 v=__float2bfloat16(0.f);
    if(r<actual&&base+k<reduction) v=x[(row0+r)*reduction+base+k];
    activation[r][k]=v;
   }
   __syncthreads();
#pragma unroll
   for(int kk=0;kk<64;kk+=16){
    wmma::fragment<wmma::matrix_a,16,16,16,BF16,wmma::row_major>a;
    wmma::fragment<wmma::matrix_b,16,16,16,BF16,wmma::row_major>b;
    wmma::load_matrix_sync(a,&activation[0][kk],64);
    wmma::load_matrix_sync(b,&weights[kk][warp*16],128);
    wmma::mma_sync(acc,a,b,acc);
   }
  }
  wmma::store_matrix_sync(&result[warp][0][0],acc,16,wmma::mem_row_major);
  __syncthreads();
  if(blockIdx.x==1&&warp==0&&lane==0){
   printf("TAIL row0=%d actual=%d feature0=%d width=%d reduction=%d out=%p start_weights=%g %g %g result=%g\n",
    row0,actual,feature0,width,reduction,y, __bfloat162float(weights[0][0]),__bfloat162float(weights[16][0]),__bfloat162float(weights[32][0]),result[warp][0][0]);
  }
  for(int i=lane;i<actual*16;i+=32){
   const int r=i/16,c=i%16;
   if(feature0+c<width) y[(row0+r)*width+feature0+c]=__float2bfloat16(result[warp][r][c]);
  }
  __syncthreads();
 }
 (void)warp_id;
}

void k_outer_dispatch(cudaStream_t stream,int groups,int width,int reduction,
 const std::vector<int>&rows,const std::vector<const void*>&a,const std::vector<const void*>&b,const std::vector<void*>&c){
 if(!groups)return;
 std::vector<int64_t>meta(3*groups);for(int g=0;g<groups;g++){meta[g]=(int64_t)a[g];meta[groups+g]=(int64_t)b[g];meta[2*groups+g]=(int64_t)c[g];}
 auto ptr=torch::empty({3*groups},torch::dtype(torch::kLong).device(torch::kCUDA));
 auto rr=torch::empty({groups},torch::dtype(torch::kInt).device(torch::kCUDA));
 cuda_ok(cudaMemcpyAsync(ptr.data_ptr(),meta.data(),meta.size()*8,cudaMemcpyHostToDevice,stream),"C47 pointers");
 cuda_ok(cudaMemcpyAsync(rr.data_ptr(),rows.data(),groups*4,cudaMemcpyHostToDevice,stream),"C47 rows");
 resident_k_outer<<<dim3((width+127)/128,groups,1),256,0,stream>>>(
  reinterpret_cast<const BF16*const*>(ptr.data_ptr<int64_t>()),
  reinterpret_cast<const BF16*const*>(ptr.data_ptr<int64_t>()+groups),
  reinterpret_cast<BF16*const*>(ptr.data_ptr<int64_t>()+2*groups),rr.data_ptr<int>(),width,reduction);
 cuda_ok(cudaPeekAtLastError(),"C47 launch");
}

// Keep one weight fragment/tile resident in shared for each K block while all
// true rows of this expert are processed. The original per-row tiling repeats
// weight loads by ceil(N/16); here K is the outer loop to eliminate that repeat.
__global__ __launch_bounds__(256)
void resident_moe(const BF16*const*xp,const BF16*const*w,float*const*out,const int*rows,int width,int reduction){
 int group=blockIdx.y,feature0=blockIdx.x*128+(threadIdx.x/32)*16,lane=threadIdx.x&31,warp=threadIdx.x/32;
 int mcount=rows[group]; if(mcount<=0)return;
 // Stage B as [K,feature] rather than [feature,K] to meet row_major fragment loader offsets.

 __shared__ BF16 activation[16][64],weights[64][128];__shared__ float result[8][16][16];
 const BF16*x=xp[group];
 wmma::fragment<wmma::accumulator,16,16,16,float>acc;
 wmma::fill_fragment(acc,0.f);
 for(int base=0;base<reduction;base+=64){
  __syncthreads(); // previous K-stage consumers must finish before overwriting this tile
  const BF16*wg=w[group]+blockIdx.x*128*reduction+base;
  for(int i=threadIdx.x;i<128*64;i+=256){int kk=i/128,feature=i%128;reinterpret_cast<uint16_t*>(weights)[i]=reinterpret_cast<const uint16_t*>(wg)[feature*reduction+kk];}
  __syncthreads();
  for(int row0=0;row0<mcount;row0+=16){
   int actual=min(16,mcount-row0);
   if(feature0<width) wmma::fill_fragment(acc,0.f);
   for(int i=threadIdx.x;i<1024;i+=256){int r=i/64,k=i%64;BF16 v=__float2bfloat16(0.f);if(r<actual&&base+k<reduction)v=x[(row0+r)*reduction+base+k];activation[r][k]=v;}
   __syncthreads();
   if(feature0<width){
   wmma::fill_fragment(acc,0.f);
   for(int kk=0;kk<64;kk+=16){
    
    __syncwarp();
    
    wmma::fragment<wmma::matrix_a,16,16,16,BF16,wmma::row_major>a;
    wmma::fragment<wmma::matrix_b,16,16,16,BF16,wmma::row_major>b;
    wmma::load_matrix_sync(a,&activation[0][kk],64);wmma::load_matrix_sync(b,&weights[kk][warp*16],128);wmma::mma_sync(acc,a,b,acc);
    wmma::store_matrix_sync(&result[warp][0][0],acc,16,wmma::mem_row_major);
    __syncwarp();
    for(int i=lane;i<actual*16;i+=32){int r=i/16,c=i%16;if(feature0+c<width)atomicAdd(out[group]+(row0+r)*width+feature0+c,result[warp][r][c]);}
   }
   __syncthreads();
   }
  }
 }
}
static bool resident_enabled=false;
void k_outer_dispatch(cudaStream_t stream,int groups,int width,int reduction,
 const std::vector<int>&rows,const std::vector<const void*>&a,const std::vector<const void*>&b,const std::vector<void*>&c);
static bool k_outer_enabled=false;
void resident_dispatch(cudaStream_t stream,int groups,int width,int reduction,
 const std::vector<int>&rows,const std::vector<const void*>&a,const std::vector<const void*>&b,const std::vector<void*>&c){
 std::vector<int64_t>meta(3*groups);for(int g=0;g<groups;g++){meta[g]=(int64_t)a[g];meta[groups+g]=(int64_t)b[g];meta[2*groups+g]=(int64_t)c[g];}
 auto ptr=torch::empty({3*groups},torch::dtype(torch::kLong).device(torch::kCUDA));
 auto rr=torch::empty({groups},torch::dtype(torch::kInt).device(torch::kCUDA));
 cuda_ok(cudaMemcpyAsync(ptr.data_ptr(),meta.data(),meta.size()*8,cudaMemcpyHostToDevice,stream),"RF_pointer");
 cuda_ok(cudaMemcpyAsync(rr.data_ptr(),rows.data(),groups*4,cudaMemcpyHostToDevice,stream),"RF_rows");
 dim3 grid((width+127)/128,groups,1);
 resident_moe<<<grid,256,0,stream>>>(
  reinterpret_cast<const BF16*const*>(ptr.data_ptr<int64_t>()),
  reinterpret_cast<const BF16*const*>(ptr.data_ptr<int64_t>()+groups),
  reinterpret_cast<float*const*>(ptr.data_ptr<int64_t>()+2*groups),rr.data_ptr<int>(),width,reduction);
 cuda_ok(cudaPeekAtLastError(),"RF_launch");
}

// Every entry represents a real routed row range. A=x [tokens,K] is row-major;
// B=weight [output,K] is read as column-major Kxoutput, yielding row-major C.
// This is the mapping validated by cutlass_proof.cu before MoE integration.
template <typename Tile, typename Warp>
void grouped_gemm_tiled(cudaStream_t stream,int groups, int output_width,int reduction,
 const std::vector<int>&rows,const std::vector<const void*>&a,
 const std::vector<const void*>&b, const std::vector<void*>&c, const std::vector<int>&expert_stride){
 using Kernel_t=typename cutlass::gemm::kernel::DefaultGemmGrouped<
  Element,Row,cutlass::ComplexTransform::kNone,8,
  Element,Col,cutlass::ComplexTransform::kNone,8,
  Element,Row,float,cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,
  Tile,Warp,cutlass::gemm::GemmShape<16,8,16>,
  OutputOp,cutlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle,4,
  cutlass::gemm::kernel::GroupScheduleMode::kDeviceOnly>::GemmKernel;
 using Group_t=cutlass::gemm::device::GemmGrouped<Kernel_t>;
 TORCH_CHECK(groups>0&&groups==int(rows.size()));
 auto options=torch::dtype(torch::kLong).device(torch::kCUDA);
 std::vector<int64_t> pointers(4*groups),leading(4*groups);
 std::vector<cutlass::gemm::GemmCoord> coords(groups);
 for(int g=0;g<groups;g++){
  coords[g]={rows[g],output_width,reduction};
  pointers[g]=reinterpret_cast<int64_t>(a[g]);
  pointers[groups+g]=reinterpret_cast<int64_t>(b[g]);
  pointers[2*groups+g]=reinterpret_cast<int64_t>(c[g]);
  pointers[3*groups+g]=reinterpret_cast<int64_t>(c[g]);
  leading[g]=leading[groups+g]=reduction;
  leading[2*groups+g]=leading[3*groups+g]=output_width;
 }
 auto dev=torch::empty({8*groups},options);
 auto strides=torch::empty({4*groups},options);
 auto problems=torch::empty({3*groups},torch::dtype(torch::kInt).device(torch::kCUDA));
 cuda_ok(cudaMemcpyAsync(dev.data_ptr(),pointers.data(),pointers.size()*8,cudaMemcpyHostToDevice,stream),"pointer arrays");
 cuda_ok(cudaMemcpyAsync(strides.data_ptr(),leading.data(),leading.size()*8,cudaMemcpyHostToDevice,stream),"leading dimensions");
 cuda_ok(cudaMemcpyAsync(problems.data_ptr(),coords.data(),coords.size()*sizeof(coords[0]),cudaMemcpyHostToDevice,stream),"problem shapes");
 typename Group_t::EpilogueOutputOp::Params params(1.f,0.f);
 typename Group_t::Arguments args(reinterpret_cast<cutlass::gemm::GemmCoord*>(problems.data_ptr()),groups,
  Group_t::sufficient(coords.data(),groups),params,
  reinterpret_cast<Element**>(dev.data_ptr<int64_t>()),
  reinterpret_cast<Element**>(dev.data_ptr<int64_t>()+groups),
  reinterpret_cast<Element**>(dev.data_ptr<int64_t>()+2*groups),
  reinterpret_cast<Element**>(dev.data_ptr<int64_t>()+3*groups),
  strides.data_ptr<int64_t>(),strides.data_ptr<int64_t>()+groups,
  strides.data_ptr<int64_t>()+2*groups,strides.data_ptr<int64_t>()+3*groups,coords.data());
 Group_t op;
 size_t bytes=op.get_workspace_size(args);
 auto workspace=torch::empty({static_cast<int64_t>(bytes+1)},torch::dtype(torch::kByte).device(torch::kCUDA));
 auto status=op.initialize(args,workspace.data_ptr());
 TORCH_CHECK(status==cutlass::Status::kSuccess,"CUTLASS init: ",int(status));
 status=op.run(stream);TORCH_CHECK(status==cutlass::Status::kSuccess,"CUTLASS run: ",int(status));
 cuda_ok(cudaPeekAtLastError(),"CUTLASS launch");
}

void grouped_gemm(cudaStream_t stream,int groups, int output_width,int reduction,
 const std::vector<int>&rows,const std::vector<const void*>&a,
 const std::vector<const void*>&b, const std::vector<void*>&c, const std::vector<int>&expert_stride){
 std::vector<int>large_rows,small_rows;std::vector<const void*>large_a,large_b,small_a,small_b;std::vector<void*>large_c,small_c;
 for(int i=0;i<groups;i++){
  auto &out_rows = rows[i]>=128 ? large_rows : small_rows;
  auto &out_a = rows[i]>=128 ? large_a : small_a;
  auto &out_b = rows[i]>=128 ? large_b : small_b;
  auto &out_c = rows[i]>=128 ? large_c : small_c;
  out_rows.push_back(rows[i]);out_a.push_back(a[i]);out_b.push_back(b[i]);out_c.push_back(c[i]);
 }
 if(!large_rows.empty()) grouped_gemm_tiled<Gemm128x64,Warp32x32>(stream,large_rows.size(),output_width,reduction,large_rows,large_a,large_b,large_c,expert_stride);
 if(!small_rows.empty()) grouped_gemm_tiled<Gemm64x64,Warp32x32>(stream,small_rows.size(),output_width,reduction,small_rows,small_a,small_b,small_c,expert_stride);
}
 
#ifdef USE_CUBLAS_GROUPED
void grouped_gemm_blas(cudaStream_t stream,int groups,int output_width,int reduction,
 const std::vector<int>&rows,const std::vector<const void*>&a,const std::vector<const void*>&b,const std::vector<void*>&c){
 static std::vector<int64_t> host(3*E);
 static std::vector<int> m(groups,output_width),n(groups),k(groups,reduction);
 static std::vector<int> lda(groups,reduction),ldb(groups,reduction),ldc(groups,output_width);
 static std::vector<int> batch(groups,1);
 static std::vector<float> alpha(groups,1.f),beta(groups,0.f);
 static_assert(sizeof(std::vector<cublasOperation_t>)==24,"unexpected ABI");
 static std::vector<cublasOperation_t> ops(groups,CUBLAS_OP_T),opb(groups,CUBLAS_OP_N);
 n.resize(groups);k.resize(groups);
 m.resize(groups);lda.resize(groups);ldb.resize(groups);ldc.resize(groups);alpha.resize(groups);beta.resize(groups);batch.resize(groups);ops.resize(groups);opb.resize(groups);
 for(int i=0;i<groups;i++){host[i]=reinterpret_cast<int64_t>(b[i]);host[groups+i]=reinterpret_cast<int64_t>(a[i]);host[2*groups+i]=reinterpret_cast<int64_t>(c[i]);}
 for(int i=0;i<groups;i++){n[i]=rows[i];k[i]=reduction;m[i]=output_width;lda[i]=ldb[i]=reduction;ldc[i]=output_width;alpha[i]=1;beta[i]=0;batch[i]=1;ops[i]=CUBLAS_OP_T;opb[i]=CUBLAS_OP_N;}
 static auto ptrs=torch::empty({3*E},torch::dtype(torch::kLong).device(torch::kCUDA));
 cudaMemcpyAsync(ptrs.data_ptr(),host.data(),host.size()*8,cudaMemcpyHostToDevice,stream);
 cuda_ok(cudaPeekAtLastError(),"copy pointer array");
 static cublasHandle_t handle;
 if(!handle){TORCH_CHECK(cublasCreate(&handle)==CUBLAS_STATUS_SUCCESS,"cuBLAS create");}
 cublasSetStream(handle,stream);
 auto rc=cublasGemmGroupedBatchedEx(handle,ops.data(),opb.data(),m.data(),n.data(),k.data(),alpha.data(),
  reinterpret_cast<const void*const*>(ptrs.data_ptr<int64_t>()),CUDA_R_16BF,lda.data(),
  reinterpret_cast<const void*const*>(ptrs.data_ptr<int64_t>()+groups),CUDA_R_16BF,ldb.data(),beta.data(),
  reinterpret_cast<void*const*>(ptrs.data_ptr<int64_t>()+2*groups),CUDA_R_16BF,ldc.data(),groups,batch.data(),CUBLAS_COMPUTE_32F);
 TORCH_CHECK(rc==CUBLAS_STATUS_SUCCESS,"cuBLAS grouped: ",int(rc));
 int version=0;TORCH_CHECK(cublasGetVersion(handle,&version)==CUBLAS_STATUS_SUCCESS,"version");
 TORCH_CHECK(version>0,"invalid version");
 if(std::getenv("DEBUG_SYNC_GROUPED"))cuda_ok(cudaStreamSynchronize(stream),"grouped debug sync");
 cuda_ok(cudaGetLastError(),"cuBLAS grouped kernel");
}
#endif
}

torch::Tensor forward(torch::Tensor x,torch::Tensor routes,torch::Tensor count_cpu,
 torch::Tensor weights,torch::Tensor w1,torch::Tensor w2,
 torch::Tensor w1s,torch::Tensor w2s){
 TORCH_CHECK(x.is_cuda()&&x.dtype()==torch::kBFloat16&&x.is_contiguous());
 TORCH_CHECK(routes.is_contiguous()&&count_cpu.device().is_cpu());
 int64_t tokens=x.size(0),nroutes=routes.numel();
 TORCH_CHECK(nroutes==tokens*K&&count_cpu.numel()==E);
 auto stream=at::cuda::getCurrentCUDAStream();
 auto packed=torch::empty({nroutes,H},x.options());
 gather_order<<<nroutes,256,0,stream>>>((const BF16*)x.data_ptr(),routes.data_ptr<int>(),(BF16*)packed.data_ptr(),nroutes);
 auto gu=torch::empty({nroutes,2*I},x.options());
 auto hidden=torch::empty({nroutes,I},x.options());
 auto down=torch::empty({nroutes,H},x.options());
 TORCH_CHECK(count_cpu.scalar_type()==torch::kInt || count_cpu.scalar_type()==torch::kLong);
 std::vector<int>rows,expert_ids,offsets;
 std::vector<const void*>a,b;
 rows.reserve(E);offsets.reserve(E);a.reserve(E);b.reserve(E);
 const auto*count32=count_cpu.scalar_type()==torch::kInt?count_cpu.data_ptr<int>():nullptr;
 const auto*count64=count_cpu.scalar_type()==torch::kLong?count_cpu.data_ptr<int64_t>():nullptr;
 int64_t start=0;
 for(int e=0;e<E;e++){
  int count=count32?count32[e]:int(count64[e]);
  if(count>0){rows.push_back(count);expert_ids.push_back(e);offsets.push_back(start);}
  start+=count;
 }
 TORCH_CHECK(start==nroutes,"route count mismatch");
 auto make=[&](torch::Tensor inputs,torch::Tensor expert_weights,int out_width){
  for(int i=0;i<int(rows.size());i++){
   a[i]=(const BF16*)inputs.data_ptr()+(int64_t)offsets[i]*inputs.stride(0);
   b[i]=(const BF16*)expert_weights.data_ptr()+(int64_t)expert_ids[i]*out_width*inputs.stride(0);
  }
 };
 auto make_outputs=[&](torch::Tensor out){
  std::vector<void*>c;c.reserve(rows.size());
  for(int i=0;i<int(rows.size());i++)c.push_back((BF16*)out.data_ptr()+(int64_t)offsets[i]*out.stride(0));
  return c;
 };
 make(packed,w1,2*I);
 grouped_gemm(stream,rows.size(),2*I,H,rows,a,b,make_outputs(gu),expert_ids);
 silu_mul<<<(nroutes*I+255)/256,256,0,stream>>>((const BF16*)gu.data_ptr(),(BF16*)hidden.data_ptr(),nroutes*I);
 make(hidden,w2,H);
 grouped_gemm(stream,rows.size(),H,I,rows,a,b,make_outputs(down),expert_ids);
 auto shared_gu=torch::empty({tokens,2*I},x.options()),shared_hidden=torch::empty({tokens,I},x.options()),shared_y=torch::empty({tokens,H},x.options());
 std::vector<int>one{int(tokens)};
 grouped_gemm(stream,1,2*I,H,one,{x.data_ptr()},{w1s.data_ptr()},{shared_gu.data_ptr()},{0});
 silu_mul<<<(tokens*I+255)/256,256,0,stream>>>((const BF16*)shared_gu.data_ptr(),(BF16*)shared_hidden.data_ptr(),tokens*I);
 grouped_gemm(stream,1,H,I,one,{shared_hidden.data_ptr()},{w2s.data_ptr()},{shared_y.data_ptr()},{0});
 auto acc=torch::empty({tokens,H},x.options().dtype(torch::kFloat));
 fp32_accumulate<<<(tokens*H+255)/256,256,0,stream>>>((const BF16*)shared_y.data_ptr(),acc.data_ptr<float>(),tokens*H);
 routed_accumulate<<<(nroutes*H+255)/256,256,0,stream>>>((const BF16*)down.data_ptr(),routes.data_ptr<int>(),(const BF16*)weights.data_ptr(),acc.data_ptr<float>(),nroutes*H);
 auto output=torch::empty({tokens,H},x.options());
 cast_to_bf16<<<(tokens*H+255)/256,256,0,stream>>>(acc.data_ptr<float>(),(BF16*)output.data_ptr(),tokens*H);
 cuda_ok(cudaPeekAtLastError(),"last launch");
 return output;
}
// Compare every original expert problem through cuBLAS, using the same
// gather/activate/reduce computations and exactly the same row pointers.
template <typename RowSource>
torch::Tensor forward_blas_impl(torch::Tensor x,torch::Tensor routes,torch::Tensor count_cpu,
 torch::Tensor weights,torch::Tensor w1,torch::Tensor w2,torch::Tensor w1s,torch::Tensor w2s){
 int64_t tokens=x.size(0),nroutes=routes.numel();auto stream=at::cuda::getCurrentCUDAStream();
 auto packed=torch::empty({nroutes,H},x.options());gather_order<<<nroutes,256,0,stream>>>((const BF16*)x.data_ptr(),routes.data_ptr<int>(),(BF16*)packed.data_ptr(),nroutes);
 auto gu=torch::empty({nroutes,2*I},x.options()),hidden=torch::empty({nroutes,I},x.options()),down=torch::empty({nroutes,H},x.options());
 const int*counts=count_cpu.data_ptr<int>();std::vector<int>rows;
 std::vector<const void*>a,b;std::vector<void*>c;int64_t cursor=0;
 for(int e=0;e<E;e++){int count=counts[e];if(count){a.push_back((const BF16*)packed.data_ptr()+cursor*H);b.push_back((const BF16*)w1.data_ptr()+(int64_t)e*2*I*H);c.push_back((BF16*)gu.data_ptr()+cursor*2*I);cursor+=count;rows.push_back(count);}}
 if(k_outer_enabled)k_outer_dispatch(stream,rows.size(),2*I,H,rows,a,b,c);else if(resident_enabled)resident_dispatch(stream,rows.size(),2*I,H,rows,a,b,c);else grouped_gemm_blas(stream,rows.size(),2*I,H,rows,a,b,c);
 silu_mul<<<(nroutes*I+255)/256,256,0,stream>>>((const BF16*)gu.data_ptr(),(BF16*)hidden.data_ptr(),nroutes*I);
 rows.clear();a.clear();b.clear();c.clear();cursor=0;
 for(int e=0;e<E;e++){int count=counts[e];if(count){rows.push_back(count);a.push_back((const BF16*)hidden.data_ptr()+cursor*I);b.push_back((const BF16*)w2.data_ptr()+(int64_t)e*H*I);c.push_back((BF16*)down.data_ptr()+cursor*H);cursor+=count;}}
 if(k_outer_enabled)k_outer_dispatch(stream,rows.size(),H,I,rows,a,b,c);else if(resident_enabled)resident_dispatch(stream,rows.size(),H,I,rows,a,b,c);else grouped_gemm_blas(stream,rows.size(),H,I,rows,a,b,c);
 auto shared_gu=torch::empty({tokens,2*I},x.options()),shared_hidden=torch::empty({tokens,I},x.options()),shared_y=torch::empty({tokens,H},x.options());std::vector<int>one{int(tokens)};
 grouped_gemm_blas(stream,1,2*I,H,one,{x.data_ptr()},{w1s.data_ptr()},{shared_gu.data_ptr()});
 silu_mul<<<(tokens*I+255)/256,256,0,stream>>>((const BF16*)shared_gu.data_ptr(),(BF16*)shared_hidden.data_ptr(),tokens*I);
 grouped_gemm_blas(stream,1,H,I,one,{shared_hidden.data_ptr()},{w2s.data_ptr()},{shared_y.data_ptr()});
 auto acc=torch::empty({tokens,H},x.options().dtype(torch::kFloat));fp32_accumulate<<<(tokens*H+255)/256,256,0,stream>>>((const BF16*)shared_y.data_ptr(),acc.data_ptr<float>(),tokens*H);
 routed_accumulate<<<(nroutes*H+255)/256,256,0,stream>>>((const BF16*)down.data_ptr(),routes.data_ptr<int>(),(const BF16*)weights.data_ptr(),acc.data_ptr<float>(),nroutes*H);
 auto output=torch::empty({tokens,H},x.options());cast_to_bf16<<<(tokens*H+255)/256,256,0,stream>>>(acc.data_ptr<float>(),(BF16*)output.data_ptr(),tokens*H);return output;
}
torch::Tensor gemm_blas(torch::Tensor x,torch::Tensor w){
 torch::Tensor out=torch::empty({x.size(0),w.size(0)},x.options());
 std::vector<int> rows{int(x.size(0))};
 grouped_gemm_blas(at::cuda::getCurrentCUDAStream(),1,w.size(0),x.size(1),rows,{x.data_ptr()},{w.data_ptr()},{out.data_ptr()});
 return out;
}
torch::Tensor gemm_blas_strided(torch::Tensor x,torch::Tensor w){
 torch::Tensor out=torch::empty({x.size(0),w.size(0)},x.options());
 auto stream=at::cuda::getCurrentCUDAStream();static cublasHandle_t h;if(!h)cublasCreate(&h);cublasSetStream(h,stream);
 float alpha=1,beta=0;
 auto st=cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,w.size(0),x.size(0),x.size(1),&alpha,w.data_ptr(),CUDA_R_16BF,w.size(1),x.data_ptr(),CUDA_R_16BF,x.size(1),&beta,out.data_ptr(),CUDA_R_16BF,w.size(0),CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT);
 TORCH_CHECK(st==CUBLAS_STATUS_SUCCESS,int(st));return out;
}
std::vector<int64_t> blas_params(torch::Tensor x,torch::Tensor w){
 auto stream=at::cuda::getCurrentCUDAStream();static cublasHandle_t h;if(!h)cublasCreate(&h);cublasSetStream(h,stream);
 cublasPointerMode_t mode;cublasAtomicsMode_t atom;
 auto mstat=cublasGetPointerMode(h,&mode);int astat=1000;
 astat=(int)cublasGetAtomicsMode(h,&atom);
 return {std::getenv("CUBLASLT_DISABLE_CPU_INSTRUCTIONS")?1:0,(int)mode,(int)atom,(int)mstat,(int)astat};
}
torch::Tensor forward_blas(torch::Tensor x,torch::Tensor routes,torch::Tensor count_cpu,torch::Tensor weights,torch::Tensor w1,torch::Tensor w2,torch::Tensor w1s,torch::Tensor w2s){return forward_blas_impl<void>(x,routes,count_cpu,weights,w1,w2,w1s,w2s);}
void resident_toggle(int v){resident_enabled=v!=0;}
void k_outer_toggle(int v){k_outer_enabled=v!=0;}
torch::Tensor k_outer_matrix(torch::Tensor x,torch::Tensor w){
 auto out=torch::empty({x.size(0),w.size(0)},x.options());
 std::vector<int>rows{int(x.size(0))};std::vector<const void*>a{x.data_ptr()},b{w.data_ptr()};std::vector<void*>c{out.data_ptr()};
 k_outer_dispatch(at::cuda::getCurrentCUDAStream(),1,w.size(0),x.size(1),rows,a,b,c);
 return out;
}
torch::Tensor resident_matrix(torch::Tensor x, torch::Tensor w){
 TORCH_CHECK(x.dim()==3 && w.dim()==3 && x.size(0)==w.size(0) && x.size(2)==w.size(2),"unit shape");
 int G=x.size(0),M=x.size(1),N=w.size(1),K=x.size(2);
 auto out=torch::zeros({G,M,N},x.options().dtype(torch::kFloat));
 std::vector<int64_t>meta(3*G);
 for(int g=0;g<G;g++){meta[g]=(int64_t)x.data_ptr()+static_cast<int64_t>(g)*M*K*2;meta[G+g]=(int64_t)w.data_ptr()+static_cast<int64_t>(g)*N*K*2;meta[2*G+g]=(int64_t)out.data_ptr()+static_cast<int64_t>(g)*M*N*4;}
 auto ptr=torch::empty({3*G},torch::dtype(torch::kLong).device(torch::kCUDA));std::vector<int>rv(G,M);
 auto rows=torch::empty({G},torch::dtype(torch::kInt).device(torch::kCUDA));auto stream=at::cuda::getCurrentCUDAStream();
 cuda_ok(cudaMemcpyAsync(ptr.data_ptr(),meta.data(),3*G*8,cudaMemcpyHostToDevice,stream),"unit pointers");
 cuda_ok(cudaMemcpyAsync(rows.data_ptr(),rv.data(),G*sizeof(int),cudaMemcpyHostToDevice,stream),"unit rows");
 resident_moe<<<dim3((N+127)/128,G,1),256,0,stream>>>((const BF16*const*)ptr.data_ptr<int64_t>(),(const BF16*const*)(ptr.data_ptr<int64_t>()+G),(float*const*)(ptr.data_ptr<int64_t>()+2*G),rows.data_ptr<int>(),N,K);
 cuda_ok(cudaPeekAtLastError(),"FP launch");return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("k_outer_matrix",&k_outer_matrix);m.def("resident_matrix",&resident_matrix);m.def("c43_enable",&resident_toggle);m.def("c47_enable",&k_outer_toggle);m.def("forward",&forward_blas);m.def("decode",&decode_c40::decode);m.def("forward_blas",&forward_blas);m.def("decode",&decode_c40::decode);m.def("gemm_blas",&gemm_blas);m.def("gemm_blas_strided",&gemm_blas_strided);m.def("blas_params",&blas_params);}
