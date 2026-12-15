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
 int e=blockIdx.x;__shared__ int destination;__shared__ int cursor;if(threadIdx.x==0)cursor=offsets[e];__syncthreads();
 for(int route=0;route<n;++route){
   if(ids[route]!=e)continue;
   if(threadIdx.x==0){destination=cursor++;routes[destination]=route;}
   __syncthreads();
   BF16*dest=packed+(int64_t)destination*H;
   const BF16*src=x+(int64_t)(route/K)*H;
   for(int j=threadIdx.x*8;j<H;j+=blockDim.x*8)
     *reinterpret_cast<uint4*>(dest+j)=*reinterpret_cast<const uint4*>(src+j);
   __syncthreads();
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
 int tokens=x.size(0),nr=tokens*K;
 auto count_tensor=torch::empty({E},ids.options().dtype(torch::kInt));
 auto offset=torch::empty({E+1},ids.options().dtype(torch::kInt));
 auto stream=at::cuda::getCurrentCUDAStream();
 counts<<<E,256,0,stream>>>(ids.data_ptr<int64_t>(),nr,count_tensor.data_ptr<int>());
 prefix<<<1,1,0,stream>>>(count_tensor.data_ptr<int>(),offset.data_ptr<int>());
 auto packed=torch::empty({nr,H},x.options()),routes=torch::empty({nr},offset.options());
 pack<<<E,128,0,stream>>>(ids.data_ptr<int64_t>(),offset.data_ptr<int>(),(const BF16*)x.data_ptr(),(BF16*)packed.data_ptr(),routes.data_ptr<int>(),nr);
 std::vector<int>offs(E+1);cok(cudaMemcpyAsync(offs.data(),offset.data_ptr(),(E+1)*sizeof(int),cudaMemcpyDeviceToHost,stream));cok(cudaStreamSynchronize(stream));
 auto gu=torch::empty({nr,2*I},x.options());auto h=torch::empty({nr,I},x.options()),down=torch::empty({nr,H},x.options());
 auto lists=torch::empty({6*E},x.options().dtype(torch::kLong));std::vector<int64_t>ptrs(6*E);
 auto handle=at::cuda::getCurrentCUDABlasHandle();
 float alpha=1.f,beta=0.f;cublasOperation_t ta=CUBLAS_OP_N,tb=CUBLAS_OP_N;
 for(int e=0;e<E;e++){
   int count=offs[e+1]-offs[e];
   if(!count)continue;
   ptrs[e]=(int64_t)(w1.data_ptr()+e*(2*I)*H);
   ptrs[E+e]=(int64_t)((BF16*)packed.data_ptr()+offs[e]*H);
   ptrs[2*E+e]=(int64_t)((BF16*)gu.data_ptr()+offs[e]*2*I);
   ptrs[3*E+e]=(int64_t)(w2.data_ptr()+e*H*I);
   ptrs[4*E+e]=(int64_t)((BF16*)h.data_ptr()+offs[e]*I);
   ptrs[5*E+e]=(int64_t)((BF16*)down.data_ptr()+offs[e]*H);
 }
 // Each actual problem is a single uniform group, passing contiguous nonempty
 // matrices. This is a correctness control for descriptor construction.
 int groups=0;
 for(int e=0;e<E;e++) if(offs[e+1]>offs[e])groups++;
 // Host and device pointer list branches must both be valid; verify device.
 std::vector<void*>one_a,bim,cim;int prev=0;
 for(int e=0;e<E;e++){
   int count=offs[e+1]-offs[e];if(!count)continue;
   int basea=e,baseb=E+e,basec=2*E+e,M=2*I,N=count,Kk=H,lda=H,ldb=H,ldc=2*I;
   std::vector<int64_t>tmp={ptrs[basea],ptrs[baseb],ptrs[basec]};
   cok(cudaMemcpyAsync(lists.data_ptr<int64_t>(),tmp.data(),3*sizeof(int64_t),cudaMemcpyHostToDevice,stream));
   auto*ptr=(const void*const*)lists.data_ptr();
   bok(cublasGemmGroupedBatchedEx(handle,&ta,&tb,&M,&N,&Kk,&alpha,ptr,CUDA_R_16BF,&lda,ptr+1,CUDA_R_16BF,&ldb,&beta,(void*const*)(ptr+2),CUDA_R_16BF,&ldc,1,&count,CUBLAS_COMPUTE_32F));
 }
 h=activate_inner(gu);
 for(int e=0;e<E;e++){
   int count=offs[e+1]-offs[e];if(!count)continue;
   std::vector<int64_t>tmp={ptrs[3*E+e],ptrs[4*E+e],ptrs[5*E+e]};
   cok(cudaMemcpyAsync(lists.data_ptr<int64_t>(),tmp.data(),3*sizeof(int64_t),cudaMemcpyHostToDevice,stream));
   int M=H,N=count,Kk=I,lda=I,ldb=I,ldc=H;auto*ptr=(const void*const*)lists.data_ptr();
   bok(cublasGemmGroupedBatchedEx(handle,&ta,&tb,&M,&N,&Kk,&alpha,ptr,CUDA_R_16BF,&lda,ptr+1,CUDA_R_16BF,&ldb,&beta,(void*const*)(ptr+2),CUDA_R_16BF,&ldc,1,&count,CUBLAS_COMPUTE_32F));
 }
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


std::vector<torch::Tensor> plan(torch::Tensor x,torch::Tensor ids){
 int64_t nr=ids.numel();auto count_tensor=torch::empty({E},ids.options().dtype(torch::kInt));auto offset=torch::empty({E+1},ids.options().dtype(torch::kInt));
 auto stream=at::cuda::getCurrentCUDAStream();
 counts<<<E,256,0,stream>>>(ids.data_ptr<int64_t>(),nr,count_tensor.data_ptr<int>());
 prefix<<<1,1,0,stream>>>(count_tensor.data_ptr<int>(),offset.data_ptr<int>());
 auto packed=torch::empty({nr,H},x.options()),routes=torch::empty({nr},offset.options());
 pack<<<E,128,0,stream>>>(ids.data_ptr<int64_t>(),offset.data_ptr<int>(),(const BF16*)x.data_ptr(),(BF16*)packed.data_ptr(),routes.data_ptr<int>(),nr);
 return {packed,routes,offset};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("routed",&routed);m.def("activate",&activate);m.def("reduce_output",&reduce_output);m.def("plan",&plan);}
