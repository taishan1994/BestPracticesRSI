#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <vector>

namespace {
using BF16 = __nv_bfloat16;
constexpr int E=256,H=4096,I=2048;
inline void blas_ok(cublasStatus_t s,const char*where){
 TORCH_CHECK(s==CUBLAS_STATUS_SUCCESS,where," status=",int(s));
}
inline void cuda_ok(cudaError_t s,const char*where){
 TORCH_CHECK(s==cudaSuccess,where," ",cudaGetErrorString(s));
}
void gemm(cublasHandle_t handle,int rows,int m,int k,
    const BF16*x,const BF16*w,BF16*y){
 // Row-major [rows,k] * [m,k]^T, expressed as column-major.
 // A=w is row [m,k]; opA=T gives [m,k]. B=x is [k,rows].
 cublasOperation_t op_a=CUBLAS_OP_N,op_b=CUBLAS_OP_T;
 const float alpha=1.0f,beta=0.0f;
 blas_ok(cublasGemmEx(handle,op_a,op_b,m,rows,k,&alpha,
   w,CUDA_R_16BF,k,x,CUDA_R_16BF,k,&beta,y,CUDA_R_16BF,m,
   CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT),"plain BF16 GEMM");
}
__global__ __launch_bounds__(256) void gather_kernel(const BF16*x,const int*r,BF16*y,int64_t n){
 int64_t i=(int64_t)blockIdx.x*256+threadIdx.x;
 if(i<n){int id=r[i/H]/8;for(int j=0;j<H;j+=256){y[i]=x[id*H+i%H];}}
}
__global__ __launch_bounds__(256) void activation_kernel(const BF16*g,BF16*h,int64_t n){
 int64_t i=(int64_t)blockIdx.x*256+threadIdx.x;
 if(i<n){int64_t row=i/I,j=i%I;float a=__bfloat162float(g[row*2*I+j]);float u=__bfloat162float(g[row*2*I+I+j]);h[i]=__float2bfloat16(a/(1.0f+expf(-a))*u);}
}
__global__ __launch_bounds__(256) void shared_init(const BF16*y,float*out,int64_t n){
 int64_t i=(int64_t)blockIdx.x*256+threadIdx.x;
 if(i<n)out[i]=__bfloat162float(y[i]);
}
__global__ __launch_bounds__(256) void routed_add(const BF16*y,const BF16*w,const int*ids,float*out,int64_t n){
 int64_t i=(int64_t)blockIdx.x*256+threadIdx.x;
 if(i<n){int64_t r=i/H;atomicAdd(out+(ids[r]/8)*H+i%H,__bfloat162float(y[i])*__bfloat162float(__ldg(w+ids[r])));}
}
__global__ __launch_bounds__(256) void output_kernel(const float*x,BF16*y,int64_t n){
 int64_t i=(int64_t)blockIdx.x*256+threadIdx.x;
 if(i<n)y[i]=__float2bfloat16(x[i]);
}
}
torch::Tensor fused(torch::Tensor x,torch::Tensor sorted_routes,
    torch::Tensor routed_weights,torch::Tensor counts_cpu,torch::Tensor routing_ids,
    torch::Tensor w1r,torch::Tensor w2r,torch::Tensor w1s,torch::Tensor w2s){
 TORCH_CHECK(x.is_cuda()&&x.scalar_type()==torch::kBFloat16&&x.is_contiguous());
 TORCH_CHECK(sorted_routes.is_contiguous()&&routing_ids.is_contiguous());
 TORCH_CHECK(counts_cpu.device().is_cpu()&&counts_cpu.numel()==E);
 TORCH_CHECK(w1r.is_contiguous()&&w2r.is_contiguous()&&w1s.is_contiguous()&&w2s.is_contiguous());
 int tokens=x.size(0),nr=tokens*8;
 auto stream=at::cuda::getCurrentCUDAStream();
 auto handle=at::cuda::getCurrentCUDABlasHandle();
 blas_ok(cublasSetStream(handle,stream),"stream");
 auto packed=torch::empty({nr,H},x.options());
 auto gu=torch::empty({nr,2*I},x.options());
 auto hidden=torch::empty({nr,I},x.options());
 auto down=torch::empty({nr,H},x.options());
 for(int64_t i=0;i<(int64_t)nr*H;i+=H){
  gather_kernel<<<1,256,0,stream>>>((BF16*)x.data_ptr(),sorted_routes.data_ptr<int>(),(BF16*)packed.data_ptr()+i,H);
 }
 auto acc=torch::empty({tokens,H},x.options().dtype(torch::kFloat));
 auto shared_gu=x @ w1s[0].transpose(0,1);
 auto shared_hidden=torch::empty({tokens,I},x.options());
 for(int64_t i=0;i<(int64_t)tokens*I;i+=I) activation_kernel<<<1,256,0,stream>>>((BF16*)shared_gu.data_ptr()+2*i,(BF16*)shared_hidden.data_ptr()+i,I);
 auto shared_down=shared_hidden @ w2s[0].transpose(0,1);
 for(int64_t i=0;i<(int64_t)tokens*H;i+=H) shared_init<<<1,256,0,stream>>>((BF16*)shared_down.data_ptr()+2*i,acc.data_ptr<float>()+i,H);
 auto*count=counts_cpu.data_ptr<int>();
 int64_t row=0;
 for(int e=0;e<E;e++){
  int c=count[e];if(!c)continue;
  gemm(handle,c,2*I,H,packed[row].data_ptr(),w1r[e].data_ptr(),gu[row].data_ptr());
  for(int i=0;i<c*I;i+=I) activation_kernel<<<1,256,0,stream>>>((BF16*)gu.data_ptr()+2*row*I+2*i,(BF16*)hidden.data_ptr()+row*I+i,I);
  gemm(handle,c,H,I,hidden[row].data_ptr(),w2r[e].data_ptr(),down[row].data_ptr());
  row+=c;
 }
 for(int64_t i=0;i<(int64_t)nr*H;i+=H) routed_add<<<1,256,0,stream>>>((BF16*)down.data_ptr()+i,(BF16*)routed_weights.data_ptr(),routing_ids.data_ptr<int>()+i/H,acc.data_ptr<float>(),H);
 auto out=torch::empty({tokens,H},x.options());
 for(int64_t i=0;i<(int64_t)tokens*H;i+=H) output_kernel<<<1,256,0,stream>>>(acc.data_ptr<float>()+i,(BF16*)out.data_ptr()+i,H);
 cuda_ok(cudaPeekAtLastError(),"last launch");
 return out;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("fused",&fused);}
