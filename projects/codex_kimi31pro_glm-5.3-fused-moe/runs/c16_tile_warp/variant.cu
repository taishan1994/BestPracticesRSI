#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cutlass/gemm/gemm.h>
#include <cutlass/gemm/kernel/default_gemm_grouped.h>
#include <cutlass/gemm/device/gemm_grouped.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cuda_bf16.h>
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
}

torch::Tensor forward(torch::Tensor x,torch::Tensor routes,torch::Tensor count_cpu,
 torch::Tensor weights,torch::Tensor w1,torch::Tensor w2,
 torch::Tensor w1s,torch::Tensor w2s){
 TORCH_CHECK(x.is_cuda()&&x.dtype()==torch::kBFloat16&&x.is_contiguous());
 TORCH_CHECK(routes.is_contiguous()&&count_cpu.device().is_cpu());
 int64_t tokens=x.size(0),nroutes=routes.numel(),allrows=nroutes+tokens;
 TORCH_CHECK(nroutes==tokens*K&&count_cpu.numel()==E);
 auto stream=at::cuda::getCurrentCUDAStream();
 auto packed=torch::empty({nroutes,H},x.options());
 gather_order<<<nroutes,256,0,stream>>>((const BF16*)x.data_ptr(),routes.data_ptr<int>(),(BF16*)packed.data_ptr(),nroutes);
 auto gu_storage=torch::empty({allrows,2*I},x.options());
 auto hidden_storage=torch::empty({allrows,I},x.options());
 auto down_storage=torch::empty({allrows,H},x.options());
 auto gu=gu_storage.narrow(0,0,nroutes),hidden=hidden_storage.narrow(0,0,nroutes),down=down_storage.narrow(0,0,nroutes);
 auto shared_gu=gu_storage.narrow(0,nroutes,tokens);
 auto get_count=[&](int64_t e){return count_cpu.scalar_type()==torch::kLong?int(count_cpu[e].item<int64_t>()):int(count_cpu[e].item<int>());};
 std::vector<int>rows,expert_ids;std::vector<const void*>a,b;
 auto make=[&](torch::Tensor inputs,torch::Tensor expert_weights,int out_width){
  rows.clear();expert_ids.clear();a.clear();b.clear();int64_t start=0;
  for(int e=0;e<E;e++){
   auto count=get_count(e);
   if(count>0){
    rows.push_back(count);expert_ids.push_back(e);
    a.push_back((const BF16*)inputs.data_ptr()+start*inputs.stride(0));
    b.push_back((const BF16*)expert_weights.data_ptr()+static_cast<int64_t>(e)*out_width*inputs.stride(0));
   }
   start+=count;
  }
  TORCH_CHECK(start==nroutes,"route count mismatch");
 };
 auto make_outputs=[&](torch::Tensor out){
  std::vector<void*>c;int64_t start=0;
  for(int i=0;i<rows.size();i++){c.push_back((BF16*)out.data_ptr()+start*out.stride(0));start+=rows[i];}
  return c;
 };
 make(packed,w1,2*I);
 auto outputs=make_outputs(gu);
 rows.push_back(tokens);a.push_back(x.data_ptr());b.push_back(w1s.data_ptr());outputs.push_back(shared_gu.data_ptr());
 grouped_gemm(stream,rows.size(),2*I,H,rows,a,b,outputs,expert_ids);
 silu_mul<<<(nroutes*I+255)/256,256,0,stream>>>((const BF16*)gu.data_ptr(),(BF16*)hidden.data_ptr(),nroutes*I);
 auto shared_hidden=torch::empty({tokens,I},x.options());
 silu_mul<<<(tokens*I+255)/256,256,0,stream>>>((const BF16*)shared_gu.data_ptr(),(BF16*)shared_hidden.data_ptr(),tokens*I);
 make(hidden,w2,H);
 outputs=make_outputs(down);
 rows.push_back(tokens);a.push_back(shared_hidden.data_ptr());b.push_back(w2s.data_ptr());outputs.push_back(down_storage.data_ptr()+nroutes*H);
 auto shared_y=down_storage.narrow(0,nroutes,tokens);
 grouped_gemm(stream,rows.size(),H,I,rows,a,b,outputs,expert_ids);
 auto acc=torch::empty({tokens,H},x.options().dtype(torch::kFloat));
 fp32_accumulate<<<(tokens*H+255)/256,256,0,stream>>>((const BF16*)shared_y.data_ptr(),acc.data_ptr<float>(),tokens*H);
 routed_accumulate<<<(nroutes*H+255)/256,256,0,stream>>>((const BF16*)down.data_ptr(),routes.data_ptr<int>(),(const BF16*)weights.data_ptr(),acc.data_ptr<float>(),nroutes*H);
 auto output=torch::empty({tokens,H},x.options());
 cast_to_bf16<<<(tokens*H+255)/256,256,0,stream>>>(acc.data_ptr<float>(),(BF16*)output.data_ptr(),tokens*H);
 cuda_ok(cudaPeekAtLastError(),"last launch");
 return output;
}
std::vector<torch::Tensor> debug_stages(torch::Tensor x,torch::Tensor routes,torch::Tensor count_cpu,torch::Tensor w1,torch::Tensor w2,torch::Tensor w1s,torch::Tensor w2s){
 int64_t tokens=x.size(0),nroutes=routes.numel(),allrows=nroutes+tokens;auto stream=at::cuda::getCurrentCUDAStream();
 auto packed=torch::empty({nroutes,H},x.options());gather_order<<<nroutes,256,0,stream>>>((const BF16*)x.data_ptr(),routes.data_ptr<int>(),(BF16*)packed.data_ptr(),nroutes);
 auto gu=torch::empty({allrows,2*I},x.options()),hidden=torch::empty({allrows,I},x.options()),down=torch::empty({allrows,H},x.options());
 std::vector<int>rows;std::vector<const void*>a,b;std::vector<void*>c;
 int64_t start=0;
 const int*counts=count_cpu.data_ptr<int32_t>();
 for(int e=0;e<E;e++){int count=counts[e];if(count){rows.push_back(count);a.push_back((BF16*)packed.data_ptr()+start*H);b.push_back((BF16*)w1.data_ptr()+(int64_t)e*2*I*H);c.push_back((BF16*)gu.data_ptr()+start*2*I);start+=count;}}
 rows.push_back(tokens);a.push_back(x.data_ptr());b.push_back(w1s.data_ptr());c.push_back((BF16*)gu.data_ptr()+nroutes*2*I);
 grouped_gemm(stream,rows.size(),2*I,H,rows,a,b,c,{});
 silu_mul<<<((nroutes+tokens)*I+255)/256,256,0,stream>>>((const BF16*)gu.data_ptr(),(BF16*)hidden.data_ptr(),allrows*I);
 rows.clear();a.clear();b.clear();c.clear();start=0;
 for(int e=0;e<E;e++){int count=counts[e];if(count){rows.push_back(count);a.push_back((BF16*)hidden.data_ptr()+start*I);b.push_back((BF16*)w2.data_ptr()+(int64_t)e*H*I);c.push_back((BF16*)down.data_ptr()+start*H);start+=count;}}
 rows.push_back(tokens);a.push_back((BF16*)hidden.data_ptr()+nroutes*I);b.push_back(w2s.data_ptr());c.push_back((BF16*)down.data_ptr()+nroutes*H);
 grouped_gemm(stream,rows.size(),H,I,rows,a,b,c,{});
 auto weights=torch::ones({nroutes},x.options());
 auto acc=torch::empty({tokens,H},x.options().dtype(torch::kFloat));fp32_accumulate<<<(tokens*H+255)/256,256,0,stream>>>((const BF16*)down.data_ptr()+nroutes*H,acc.data_ptr<float>(),tokens*H);
 routed_accumulate<<<(nroutes*H+255)/256,256,0,stream>>>((const BF16*)down.data_ptr(),routes.data_ptr<int>(),(const BF16*)weights.data_ptr(),acc.data_ptr<float>(),nroutes*H);
 auto output=torch::empty({tokens,H},x.options());cast_to_bf16<<<(tokens*H+255)/256,256,0,stream>>>(acc.data_ptr<float>(),(BF16*)output.data_ptr(),tokens*H);
 return {packed,gu,hidden,down,output};
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("forward",&forward);m.def("debug_stages",&debug_stages);}
