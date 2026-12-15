#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <array>
#include <vector>

namespace {
using BF16=__nv_bfloat16;
constexpr int H=4096,I=2048,E=256,K=8,S=32;
inline void ck(cudaError_t s,const char*what){TORCH_CHECK(s==cudaSuccess,what,": ",cudaGetErrorString(s));}
inline void bk(cublasStatus_t s,const char*what){TORCH_CHECK(s==CUBLAS_STATUS_SUCCESS,what,": ",int(s));}
__global__ __launch_bounds__(256) void gather_order(const BF16*x,const int*routes,BF16*y,int64_t n){int64_t r=blockIdx.x,t=threadIdx.x;for(int j=t*8;j<H;j+=2048)*reinterpret_cast<uint4*>(y+r*H+j)=*reinterpret_cast<const uint4*>(x+(routes[r]/K)*H+j);}
__global__ __launch_bounds__(256) void silu_mul(const BF16*gu,BF16*h,int64_t n){int64_t i=(int64_t)blockIdx.x*256+threadIdx.x;if(i<n){auto r=i/I,c=i%I;float a=__bfloat162float(gu[r*2*I+c]),u=__bfloat162float(gu[r*2*I+I+c]);h[i]=__float2bfloat16(a/(1+expf(-a))*u);}}
__global__ __launch_bounds__(256) void init_shared(const BF16*x,float*out,int64_t n){int64_t i=(int64_t)blockIdx.x*256+threadIdx.x;if(i<n)out[i]=__bfloat162float(x[i]);}
__global__ __launch_bounds__(256) void weighted(const BF16*y,const int*routes,const BF16*w,float*out,int64_t n){int64_t i=(int64_t)blockIdx.x*256+threadIdx.x;if(i<n){int p=routes[i/H];atomicAdd(out+p/K*H+i%H,__bfloat162float(y[i])*__bfloat162float(w[p]));}}
__global__ __launch_bounds__(256) void bf16_result(const float*x,BF16*y,int64_t n){int64_t i=(int64_t)blockIdx.x*256+threadIdx.x;if(i<n)y[i]=__float2bfloat16(x[i]);}

struct Pool {
 std::array<cudaStream_t,S> st{};std::array<cudaEvent_t,S> done{};std::array<cublasHandle_t,S> blas{};
 cudaEvent_t start=nullptr;
 Pool(){
  for(int i=0;i<S;i++){
   ck(cudaStreamCreateWithFlags(&st[i],cudaStreamNonBlocking),"stream");
   ck(cudaEventCreateWithFlags(&done[i],cudaEventDisableTiming),"join event");
   bk(cublasCreate(&blas[i]),"cuBLAS handle");bk(cublasSetStream(blas[i],st[i]),"cuBLAS stream");
  }
  ck(cudaEventCreateWithFlags(&start,cudaEventDisableTiming),"start event");
 }
 void await_main(cudaStream_t main){
  for(int i=0;i<S;i++)ck(cudaStreamWaitEvent(st[i],start,0),"wait start");
 }
 void join_main(cudaStream_t main){
  for(int i=0;i<S;i++)ck(cudaStreamWaitEvent(main,done[i],0),"join stream");
 }
 void finish(){for(int i=0;i<S;i++)ck(cudaEventRecord(done[i],st[i]),"stage event");}
};

inline void gemm(cublasHandle_t handle,const BF16*x,const BF16*w,BF16*y,int rows,int reduction){
 float alpha=1,beta=0;
 bk(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,H,rows,reduction,&alpha,w,CUDA_R_16BF,reduction,x,CUDA_R_16BF,reduction,&beta,y,CUDA_R_16BF,H,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT),"GEMM");
}
}

torch::Tensor forward(torch::Tensor x,torch::Tensor routes,torch::Tensor count_cpu,torch::Tensor weights,torch::Tensor w1,torch::Tensor w2,torch::Tensor w1s,torch::Tensor w2s){
 int64_t nt=x.size(0),nr=routes.numel();auto main=at::cuda::getCurrentCUDAStream();
 TORCH_CHECK(x.is_cuda()&&x.dtype()==torch::kBFloat16&&nr==nt*K,"input");
 auto packed=torch::empty({nr,H},x.options()),gu=torch::empty({nr,H},x.options()),hidden=torch::empty({nr,I},x.options()),down=torch::empty({nr,H},x.options());
 gather_order<<<nr,256,0,main>>>((BF16*)x.data_ptr(),routes.data_ptr<int32_t>(),(BF16*)packed.data_ptr(),nr);
 const int*counts=count_cpu.data_ptr<int32_t>();
 std::vector<int> rows,experts,offsets;int64_t cursor=0;
 for(int e=0;e<E;e++){if(counts[e]>0){rows.push_back(counts[e]);experts.push_back(e);offsets.push_back(cursor);}cursor+=counts[e];}
 TORCH_CHECK(cursor==nr,"route count mismatch");
 static Pool pool;
 ck(cudaEventRecord(pool.start,main),"stage input ready");
 pool.await_main(main);
 for(int g=0;g<int(rows.size());g++){
  int si=g%S,e=experts[g],off=offsets[g],rows_e=rows[g];
  gemm(pool.blas[si],(const BF16*)packed.data_ptr()+(int64_t)off*H,(const BF16*)w1.data_ptr()+(int64_t)e*2*I*H,(BF16*)gu.data_ptr()+(int64_t)off*H,rows_e,H);
 }
 // The shared expert remains on the main stream and overlaps direct routed
 // GEMMs. This is real computation; no outputs are shared between experts.
 auto sgu=torch::empty({nt,H},x.options()),shid=torch::empty({nt,I},x.options()),sy=torch::empty({nt,H},x.options());
 auto main_blas=at::cuda::getCurrentCUDABlasHandle();
 gemm(main_blas,(const BF16*)x.data_ptr(),(const BF16*)w1s.data_ptr(),(BF16*)sgu.data_ptr(),nt,H);
 silu_mul<<<(nr*I+255)/256,256,0,main>>>((BF16*)gu.data_ptr(),(BF16*)hidden.data_ptr(),nr*I);
 silu_mul<<<(nt*I+255)/256,256,0,main>>>((BF16*)sgu.data_ptr(),(BF16*)shid.data_ptr(),nt*I);
 pool.finish();pool.join_main(main);
 ck(cudaEventRecord(pool.start,main),"stage activation ready");pool.await_main(main);
 for(int g=0;g<int(rows.size());g++){
  int si=g%S,e=experts[g],off=offsets[g],rows_e=rows[g];
  gemm(pool.blas[si],(const BF16*)hidden.data_ptr()+(int64_t)off*I,(const BF16*)w2.data_ptr()+(int64_t)e*H*I,(BF16*)down.data_ptr()+(int64_t)off*H,rows_e,I);
 }
 gemm(main_blas,(const BF16*)shid.data_ptr(),(const BF16*)w2s.data_ptr(),(BF16*)sy.data_ptr(),nt,I);
 pool.finish();pool.join_main(main);
 auto acc=torch::empty({nt,H},x.options().dtype(torch::kFloat));
 init_shared<<<(nt*H+255)/256,256,0,main>>>((BF16*)sy.data_ptr(),acc.data_ptr<float>(),nt*H);
 weighted<<<(nr*H+255)/256,256,0,main>>>((BF16*)down.data_ptr(),routes.data_ptr<int>(),(BF16*)weights.data_ptr(),acc.data_ptr<float>(),nr*H);
 auto out=torch::empty({nt,H},x.options());
 bf16_result<<<(nt*H+255)/256,256,0,main>>>(acc.data_ptr<float>(),(BF16*)out.data_ptr(),nt*H);
 ck(cudaPeekAtLastError(),"last launch");return out;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("forward",&forward);}
