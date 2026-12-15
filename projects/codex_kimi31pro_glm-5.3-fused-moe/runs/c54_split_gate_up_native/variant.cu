#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cutlass/gemm/gemm.h>
#include <cutlass/gemm/kernel/default_gemm_grouped.h>
#include <cutlass/gemm/device/gemm_grouped.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <vector>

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
static bool c54_split_w1=false;
void set_split_w1(int enabled){c54_split_w1=enabled!=0;}
void grouped_gemm_blas(cudaStream_t stream,int groups,int output_width,int reduction,
 const std::vector<int>&rows,const std::vector<const void*>&a,const std::vector<const void*>&b,const std::vector<void*>&c){
 if(c54_split_w1 && output_width==2*I && reduction==H){
  // Keep every expert row and the original K: these are the two individual
  // halves of the exact same W1 tensor, not approximate sparse computation.
  std::vector<const void*>gate_weights, up_weights;
  std::vector<void*>gate_out, up_out;
  for(int g=0;g<groups;g++){
   gate_weights.push_back(b[g]);
   up_weights.push_back(static_cast<const BF16*>(b[g])+(int64_t)I*H);
   gate_out.push_back(c[g]);
   up_out.push_back(static_cast<BF16*>(c[g])+I);
  }
  grouped_gemm_blas(stream,groups,I,reduction,rows,a,gate_weights,gate_out);
  grouped_gemm_blas(stream,groups,I,reduction,rows,a,up_weights,up_out);
  return;
 }

 // All metadata passed to this API is host memory, but this temporary
 // pointer staging is copied asynchronously to device memory.  Recursive
 // gate/up calls may enqueue before that copy executes; the upstream copy
 // still reads host[].  Do not let the later call overwrite it in place.
 // These three pointer vectors stay alive until the caller completes and
 // synchronizes on its CUDA work; there is no outstanding parent CUDA call
 // when this synchronous C++ function returns from the second child.
 std::vector<int64_t> host(3*E);
 std::vector<torch::Tensor> live_pointer_copies;
 live_pointer_copies.reserve(4);
 std::vector<int> m(groups,output_width),n(groups),k(groups,reduction);
 std::vector<int> lda(groups,reduction),ldb(groups,reduction),ldc(groups,output_width);
 std::vector<int> batch(groups,1);
 std::vector<float> alpha(groups,1.f),beta(groups,0.f);
 static_assert(sizeof(std::vector<cublasOperation_t>)==24,"unexpected ABI");
 std::vector<cublasOperation_t> ops(groups,CUBLAS_OP_T),opb(groups,CUBLAS_OP_N);
 n.resize(groups);k.resize(groups);
 m.resize(groups);lda.resize(groups);ldb.resize(groups);ldc.resize(groups);alpha.resize(groups);beta.resize(groups);batch.resize(groups);ops.resize(groups);opb.resize(groups);
 for(int i=0;i<groups;i++){host[i]=reinterpret_cast<int64_t>(b[i]);host[groups+i]=reinterpret_cast<int64_t>(a[i]);host[2*groups+i]=reinterpret_cast<int64_t>(c[i]);}
 for(int i=0;i<groups;i++){n[i]=rows[i];k[i]=reduction;m[i]=output_width;lda[i]=ldb[i]=reduction;ldc[i]=output_width;alpha[i]=1;beta[i]=0;batch[i]=1;ops[i]=CUBLAS_OP_T;opb[i]=CUBLAS_OP_N;}
 // Likewise, each child needs a distinct device pointer-array destination.
 // Holding these tensors in this host frame also prevents allocator reuse
 // until both children have copied their arrays on the stream.
 auto ptrs=torch::empty({3*E},torch::dtype(torch::kLong).device(torch::kCUDA));
 live_pointer_copies.clear();
 live_pointer_copies.push_back(ptrs);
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

struct C50Shared { torch::Tensor gate_up, hidden, y; };
static bool c50_toggle_flag=false;
static cudaStream_t c50_side_stream=nullptr;
static cudaEvent_t c50_start_event=nullptr,c50_end_event=nullptr;
static void c50_toggle(int enabled){
 c50_toggle_flag=enabled!=0;
 if(!c50_toggle_flag||c50_side_stream)return;
 TORCH_CHECK(cudaStreamCreateWithFlags(&c50_side_stream,cudaStreamNonBlocking)==cudaSuccess,"C50 stream");
 TORCH_CHECK(cudaEventCreateWithFlags(&c50_start_event,cudaEventDisableTiming)==cudaSuccess,"C50 start");
 TORCH_CHECK(cudaEventCreateWithFlags(&c50_end_event,cudaEventDisableTiming)==cudaSuccess,"C50 end");
}
static void c50_gemm(cublasHandle_t handle,const torch::Tensor&x,const torch::Tensor&w,torch::Tensor&y){
 const int reduction=x.size(1);
 const int width=w.dim()==3 ? w.size(1) : w.size(0);
 TORCH_CHECK(w.dim()==2 || (w.dim()==3&&w.size(0)==1),"C50 weight rank");
 TORCH_CHECK(w.is_contiguous() && y.size(1)==width,"C50 width");
 const float alpha=1.0f,beta=0.0f;
 TORCH_CHECK(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,width,x.size(0),reduction,&alpha,
  w.data_ptr(),CUDA_R_16BF,reduction,x.data_ptr(),CUDA_R_16BF,reduction,&beta,
  y.data_ptr(),CUDA_R_16BF,width,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT)==CUBLAS_STATUS_SUCCESS,"C50 GEMM");
}
static C50Shared c50_begin(cudaStream_t main,torch::Tensor const&x,torch::Tensor const&w1,torch::Tensor const&w2){
 C50Shared shared;
 shared.gate_up=torch::empty({x.size(0),2*I},x.options());
 shared.hidden=torch::empty({x.size(0),I},x.options());
 shared.y=torch::empty({x.size(0),H},x.options());
 cuda_ok(cudaEventRecord(c50_start_event,main),"C50 input event");
 cuda_ok(cudaStreamWaitEvent(c50_side_stream,c50_start_event,0),"C50 x dependency");
 static cublasHandle_t handle;
 if(!handle)TORCH_CHECK(cublasCreate(&handle)==CUBLAS_STATUS_SUCCESS,"C50 handle");
 TORCH_CHECK(cublasSetStream(handle,c50_side_stream)==CUBLAS_STATUS_SUCCESS,"C50 stream binding");
 c50_gemm(handle,x,w1,shared.gate_up);
 silu_mul<<<(x.size(0)*I+255)/256,256,0,c50_side_stream>>>((const BF16*)shared.gate_up.data_ptr(),(BF16*)shared.hidden.data_ptr(),x.size(0)*I);
 c50_gemm(handle,shared.hidden,w2,shared.y);
 cuda_ok(cudaEventRecord(c50_end_event,c50_side_stream),"C50 shared end");
 return shared;
}
static void c50_join(cudaStream_t main,const C50Shared&shared){(void)shared;
 cuda_ok(cudaStreamWaitEvent(main,c50_end_event,0),"C50 output dependency");
}
// Compare every original expert problem through cuBLAS, using the same
// gather/activate/reduce computations and exactly the same row pointers.
template <typename RowSource>
torch::Tensor forward_blas_impl(torch::Tensor x,torch::Tensor routes,torch::Tensor count_cpu,
 torch::Tensor weights,torch::Tensor w1,torch::Tensor w2,torch::Tensor w1s,torch::Tensor w2s){
 int64_t tokens=x.size(0),nroutes=routes.numel();auto stream=at::cuda::getCurrentCUDAStream();
 C50Shared shared_work;
 torch::Tensor shared_gu,shared_hidden,shared_y;
 if(c50_toggle_flag){
  shared_work=c50_begin(stream,x,w1s,w2s);
  shared_gu=shared_work.gate_up;shared_hidden=shared_work.hidden;shared_y=shared_work.y;
 }
 auto packed=torch::empty({nroutes,H},x.options());gather_order<<<nroutes,256,0,stream>>>((const BF16*)x.data_ptr(),routes.data_ptr<int>(),(BF16*)packed.data_ptr(),nroutes);
 auto gu=torch::empty({nroutes,2*I},x.options()),hidden=torch::empty({nroutes,I},x.options()),down=torch::empty({nroutes,H},x.options());
 const int*counts=count_cpu.data_ptr<int>();std::vector<int>rows;
 std::vector<const void*>a,b;std::vector<void*>c;int64_t cursor=0;
 for(int e=0;e<E;e++){int count=counts[e];if(count){a.push_back((const BF16*)packed.data_ptr()+cursor*H);b.push_back((const BF16*)w1.data_ptr()+(int64_t)e*2*I*H);c.push_back((BF16*)gu.data_ptr()+cursor*2*I);cursor+=count;rows.push_back(count);}}
 grouped_gemm_blas(stream,rows.size(),2*I,H,rows,a,b,c);
 silu_mul<<<(nroutes*I+255)/256,256,0,stream>>>((const BF16*)gu.data_ptr(),(BF16*)hidden.data_ptr(),nroutes*I);
 rows.clear();a.clear();b.clear();c.clear();cursor=0;
 for(int e=0;e<E;e++){int count=counts[e];if(count){rows.push_back(count);a.push_back((const BF16*)hidden.data_ptr()+cursor*I);b.push_back((const BF16*)w2.data_ptr()+(int64_t)e*H*I);c.push_back((BF16*)down.data_ptr()+cursor*H);cursor+=count;}}
 grouped_gemm_blas(stream,rows.size(),H,I,rows,a,b,c);
 if(!c50_toggle_flag){shared_gu=torch::empty({tokens,2*I},x.options());shared_hidden=torch::empty({tokens,I},x.options());shared_y=torch::empty({tokens,H},x.options());}std::vector<int>one{int(tokens)};
 if(!c50_toggle_flag)grouped_gemm_blas(stream,1,2*I,H,one,{x.data_ptr()},{w1s.data_ptr()},{shared_gu.data_ptr()});
 silu_mul<<<(tokens*I+255)/256,256,0,stream>>>((const BF16*)shared_gu.data_ptr(),(BF16*)shared_hidden.data_ptr(),tokens*I);
 if(!c50_toggle_flag)grouped_gemm_blas(stream,1,H,I,one,{shared_hidden.data_ptr()},{w2s.data_ptr()},{shared_y.data_ptr()});
 else c50_join(stream,shared_work);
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
torch::Tensor probe_w1(torch::Tensor x,torch::Tensor weights,int64_t rows0,int64_t rows1,bool split){
 TORCH_CHECK(x.size(0)==rows0+rows1&&x.size(1)==H);
 TORCH_CHECK(weights.size(0)==2&&weights.size(1)==2*I&&weights.size(2)==H);
 std::vector<int>rows{int(rows0),int(rows1)};
 auto y=torch::empty({x.size(0),2*I},x.options());
 std::vector<const void*>a{static_cast<const BF16*>(x.data_ptr()),static_cast<const BF16*>(x.data_ptr())+rows0*H};
 std::vector<const void*>b{weights.data_ptr(),static_cast<const BF16*>(weights.data_ptr())+(int64_t)2*I*H};
 std::vector<void*>c{y.data_ptr(),static_cast<BF16*>(y.data_ptr())+rows0*2*I};
 auto stream=at::cuda::getCurrentCUDAStream();set_split_w1(split);
 grouped_gemm_blas(stream,2,2*I,H,rows,a,b,c);
 cuda_ok(cudaStreamSynchronize(stream),"W1 probe sync");
 return y;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("probe_w1",&probe_w1);m.def("set_split_w1", &set_split_w1);m.def("shared_toggle",&c50_toggle);m.def("forward",&forward_blas);m.def("decode",&decode_c40::decode);m.def("forward_blas",&forward_blas);m.def("decode",&decode_c40::decode);m.def("gemm_blas",&gemm_blas);m.def("gemm_blas_strided",&gemm_blas_strided);m.def("blas_params",&blas_params);}
