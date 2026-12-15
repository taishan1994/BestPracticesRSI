#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <vector>
#include <cstdint>
namespace {
using BF16=__nv_bfloat16;
constexpr int E=256,H=4096,I=2048,K=8;
inline void cok(cudaError_t r){TORCH_CHECK(r==cudaSuccess,cudaGetErrorString(r));}
inline void bok(cublasStatus_t r){TORCH_CHECK(r==CUBLAS_STATUS_SUCCESS,"cuBLAS status=",int(r));}
__global__ __launch_bounds__(256) void counts(const int64_t*ids,int n,int*out){
 int e=blockIdx.x,c=0;for(int i=threadIdx.x;i<n;i+=256)c+=(ids[i]==e);
 for(int d=16;d;d>>=1)c+=__shfl_down_sync(~0u,c,d);
 __shared__ int warpsum[8];
 if(threadIdx.x%32==0)warpsum[threadIdx.x/32]=c;__syncthreads();
 if(threadIdx.x==0){int sum=0;for(int i=0;i<8;i++)sum+=warpsum[i];out[e]=sum;}
}
__global__ void prefix(int*counts,int*offsets){if(blockIdx.x==0&&threadIdx.x==0){int s=0;for(int e=0;e<E;e++){offsets[e]=s;s+=counts[e];}offsets[E]=s;}}
__global__ __launch_bounds__(128) void pack(const int64_t*ids,const int*offsets,const BF16*x,BF16*packed,int*routes,int n){
 int e=blockIdx.x,r=offsets[e];
 for(int i=threadIdx.x;i<n;i+=blockDim.x) if(ids[i]==e){
   int dest=r++;routes[dest]=i;
   for(int j=threadIdx.x*8;j<H;j+=blockDim.x*8){
     const int64_t src=(int64_t)(i/K)*H+j;
     *reinterpret_cast<uint4*>(packed+(int64_t)dest*H+j)=*reinterpret_cast<const uint4*>(x+src);
   }
 }
}
__global__ __launch_bounds__(256) void activation(const BF16*gu,BF16*h,int64_t n){
 int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;if(i<n){int64_t row=i/I,j=i%I;float a=__bfloat162float(__ldg(gu+row*2*I+j));float u=__bfloat162float(__ldg(gu+row*2*I+I+j));h[i]=__float2bfloat16(a/(1.f+expf(-a))*u);}
}
__global__ __launch_bounds__(256) void reduce(const BF16*shared,const BF16*down,const BF16*weights,const int*routes,BF16*out,int64_t n){
 int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;if(i<n){float v=__bfloat162float(shared[i]);int64_t routed_row=i/H,token=routes[routed_row]/K,col=i%H;atomicAdd(&out[token*H+col],__float2bfloat16(__bfloat162float(down[i])*__bfloat162float(weights[routed_row]))); }
}
// Initial shared output and all routed terms are accumulated in FP32.
__global__ __launch_bounds__(256) void init_accum(const BF16*shared,float*acc,int64_t n){int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;if(i<n)acc[i]=__bfloat162float(shared[i]);}
__global__ __launch_bounds__(256) void reduce_f32(const BF16*down,const BF16*weights,const int*routes,float*acc,int64_t n){
 int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;if(i<n){int64_t r=i/H;atomicAdd(acc+(routes[r]/K)*H+i%H,__bfloat162float(down[i])*__bfloat162float(weights[r]));}
}
__global__ __launch_bounds__(256) void finish(const float*acc,BF16*out,int64_t n){int64_t i=(int64_t)blockIdx.x*blockDim.x+threadIdx.x;if(i<n)out[i]=__float2bfloat16(acc[i]);}
struct HostArgs{
 std::vector<cublasOperation_t>a_op,b_op;std::vector<int>m,n,k,lda,ldb,ldc,g;std::vector<float>alpha,beta;
 explicit HostArgs(int groups):a_op(groups,CUBLAS_OP_T),b_op(groups,CUBLAS_OP_N),m(groups),n(groups),k(groups),lda(groups),ldb(groups),ldc(groups),g(groups,1),alpha(groups,1.f),beta(groups,0.f){}
 void set(int i,int M,int N,int K){m[i]=M;n[i]=N;k[i]=K;lda[i]=ldb[i]=K;ldc[i]=M;}

};
void call_gemm(cublasHandle_t handle,const HostArgs&p,const int64_t*ptrs,int offset){
 auto a=(const void*const*)(ptrs+offset);auto b=(const void*const*)(ptrs+offset+p.n.size());auto c=(void*const*)(ptrs+offset+2*p.n.size());
 bok(cublasGemmGroupedBatchedEx(handle,p.a_op.data(),p.b_op.data(),p.m.data(),p.n.data(),p.k.data(),p.alpha.data(),
 a,CUDA_R_16BF,p.lda.data(),b,CUDA_R_16BF,p.ldb.data(),p.beta.data(),c,CUDA_R_16BF,p.ldc.data(),p.n.size(),p.g.data(),CUBLAS_COMPUTE_32F));
}
void write_lists(const std::vector<int64_t>&values,torch::Tensor&meta,int begin){cok(cudaMemcpyAsync(meta.data_ptr<int64_t>()+begin,values.data(),values.size()*sizeof(int64_t),cudaMemcpyHostToDevice,at::cuda::getCurrentCUDAStream()));}

torch::Tensor activate_inner(torch::Tensor gu){auto h=torch::empty({gu.size(0),I},gu.options());activation<<<(gu.size(0)*I+255)/256,256,0,at::cuda::getCurrentCUDAStream()>>>((const BF16*)gu.data_ptr(),(BF16*)h.data_ptr(),h.numel());return h;}
}
// Correctness-first routed grouped implementation. It uses the complete expert
// table and supports zero-sized experts, returning the exact routed row set.
std::vector<torch::Tensor> routed(torch::Tensor x,torch::Tensor ids,torch::Tensor w1,torch::Tensor w2){
 TORCH_CHECK(ids.is_contiguous()&&ids.scalar_type()==torch::kLong,"contiguous int64 routing");
 TORCH_CHECK(ids.numel()%K==0&&x.is_contiguous()&&x.scalar_type()==torch::kBFloat16,"benchmark BF16 routing layout");
 TORCH_CHECK(torch::all((ids>=0)&(ids<E)).item<bool>(),"expert index range");
 int tokens=x.size(0),nr=tokens*K;

 auto count_tensor=torch::empty({E},ids.options().dtype(torch::kInt));
 auto offset=torch::empty({E+1},ids.options().dtype(torch::kInt));
 auto stream=at::cuda::getCurrentCUDAStream();
 counts<<<E,256,0,stream>>>(ids.data_ptr<int64_t>(),nr,count_tensor.data_ptr<int>());
 prefix<<<1,1,0,stream>>>(count_tensor.data_ptr<int>(),offset.data_ptr<int>());
 auto packed=torch::empty({nr,H},x.options()),routes=torch::empty({nr},offset.options());
 pack<<<E,128,0,stream>>>(ids.data_ptr<int64_t>(),offset.data_ptr<int>(),(const BF16*)x.data_ptr(),(BF16*)packed.data_ptr(),routes.data_ptr<int>(),nr);
 std::vector<int>offs(E+1);
 cok(cudaMemcpyAsync(offs.data(),offset.data_ptr(),(E+1)*sizeof(int),cudaMemcpyDeviceToHost,stream));cok(cudaStreamSynchronize(stream));
 auto gu=torch::empty({nr,2*I},x.options());
 auto h=torch::empty({nr,I},x.options()),down=torch::empty({nr,H},x.options());
 auto p1=torch::empty({3,E},torch::dtype(torch::kLong).device(torch::kCUDA));
 auto p2=torch::empty({3,E},torch::dtype(torch::kLong).device(torch::kCUDA));
 std::vector<int64_t> pv1(3*E),pv2(3*E);
 HostArgs g1(E),g2(E);
 std::vector<int>g1n,g1m,g1k,g1la,g1lb,g1lc,g1s,g2n,g2m,g2k,g2la,g2lb,g2lc,g2s;
 std::vector<cublasOperation_t>g1a,g1b,g2a,g2b;std::vector<float>g1alpha,g1beta,g2alpha,g2beta;
 int last=-1;
 for(int e=0;e<E;++e){
   int n=offs[e+1]-offs[e];
   // cuBLAS grouped kernels do not consistently accept M,N=0. Empty experts
   // are represented by a zero-problem group (contractual zero work), while
   // nonzero groups retain exactly one contiguous expert matrix per problem.
   g1.set(e,2*I,n,H);g2.set(e,H,n,I);g1.g[e]=n?1:0;g2.g[e]=n?1:0;
   pv1[e]=(int64_t)w1[e].data_ptr();pv1[E+e]=(int64_t)((BF16*)packed.data_ptr()+(int64_t)offs[e]*H);pv1[2*E+e]=(int64_t)((BF16*)gu.data_ptr()+offs[e]*2*I);
   pv2[e]=(int64_t)w2[e].data_ptr();pv2[E+e]=(int64_t)((BF16*)h.data_ptr()+offs[e]*I);pv2[2*E+e]=(int64_t)((BF16*)down.data_ptr()+offs[e]*H);
   // Safe base pointers for empty slots; zero group count does no arithmetic.
   if(!offs[e]){pv1[E+e]=(int64_t)(BF16*)packed.data_ptr();pv1[2*E+e]=(int64_t)gu.data_ptr();pv2[E+e]=(int64_t)h.data_ptr();pv2[2*E+e]=(int64_t)down.data_ptr();}
 }
 write_lists(pv1,p1,0);write_lists(pv2,p2,0);
 call_gemm(at::cuda::getCurrentCUDABlasHandle(),g1,p1.data_ptr<int64_t>(),0);
 h=activate_inner(gu);
 call_gemm(at::cuda::getCurrentCUDABlasHandle(),g2,p2.data_ptr<int64_t>(),0);
 return {down,routes,offset};
}

torch::Tensor activate(torch::Tensor gu){
 TORCH_CHECK(gu.is_contiguous()&&gu.dim()==2&&gu.size(1)==2*I,"shape");
 auto h=torch::empty({gu.size(0),I},gu.options());
 activation<<<(h.numel()+255)/256,256,0,at::cuda::getCurrentCUDAStream()>>>((const BF16*)gu.data_ptr(),(BF16*)h.data_ptr(),h.numel());return h;
}
torch::Tensor reduce_output(torch::Tensor shared,torch::Tensor y,torch::Tensor routes,torch::Tensor weights){
 int64_t count=shared.numel();
 auto acc=torch::empty_like(shared,shared.options().dtype(torch::kFloat));
 auto out=torch::empty_like(shared);
 init_accum<<<(count+255)/256,256,0,at::cuda::getCurrentCUDAStream()>>>((const BF16*)shared.data_ptr(),acc.data_ptr<float>(),count);
 auto nroutes=routes.numel();
 reduce_f32<<<(y.numel()+255)/256,256,0,at::cuda::getCurrentCUDAStream()>>>((const BF16*)y.data_ptr(),(const BF16*)weights.data_ptr(),routes.data_ptr<int>(),acc.data_ptr<float>(),y.numel());
 finish<<<(count+255)/256,256,0,at::cuda::getCurrentCUDAStream()>>>((const float*)acc.data_ptr(),(BF16*)out.data_ptr(),count);
 return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("routed",&routed);m.def("activate",&activate);m.def("reduce_output",&reduce_output);}
