#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <vector>
#include <algorithm>

namespace {
using BF16=__nv_bfloat16;
constexpr int E=256,H=4096,I=2048,K=8;
inline void cuda_ok(cudaError_t s,const char*where){TORCH_CHECK(s==cudaSuccess,where,": ",cudaGetErrorString(s));}
inline void blas_ok(cublasStatus_t s,const char*where){TORCH_CHECK(s==CUBLAS_STATUS_SUCCESS,where,": ",int(s));}
__global__ __launch_bounds__(256) void gather(const BF16*x,const int*routes,BF16*y,int64_t rows){int64_t r=blockIdx.x,t=threadIdx.x;for(int j=t*8;j<H;j+=2048){*reinterpret_cast<uint4*>(y+r*H+j)=*reinterpret_cast<const uint4*>(x+(routes[r]/K)*H+j);}}
__global__ __launch_bounds__(256) void activation(const BF16*g,BF16*h,int64_t n){int64_t i=(int64_t)blockIdx.x*256+threadIdx.x;if(i<n){int64_t r=i/I,c=i%I;float a=__bfloat162float(__ldg(g+r*2*I+c)),u=__bfloat162float(__ldg(g+r*2*I+I+c));h[i]=__float2bfloat16(a/(1.f+expf(-a))*u);}}
__global__ __launch_bounds__(256) void unused_sum_outputs(const BF16*down,const int*route,const BF16*weight,const BF16*shared,BF16*out,int64_t n){int64_t i=(int64_t)blockIdx.x*256+threadIdx.x;if(i<n){int p=route[i/H];atomicAdd(out+p/K*H+i%H,__float2bfloat16(__bfloat162float(down[i])*__bfloat162float(weight[p])));}}
__global__ __launch_bounds__(256) void unused_from_shared(const BF16*shared,BF16*out,int64_t n){int64_t i=(int64_t)blockIdx.x*256+threadIdx.x;if(i<n)out[i]=shared[i];}
__global__ __launch_bounds__(256) void shared_acc(const BF16*shared,float*out,int64_t n){int64_t i=(int64_t)blockIdx.x*256+threadIdx.x;if(i<n)out[i]=__bfloat162float(shared[i]);}
__global__ __launch_bounds__(256) void sum_f32(const BF16*down,const int*route,const BF16*weight,float*acc,int64_t n){int64_t i=(int64_t)blockIdx.x*256+threadIdx.x;if(i<n){int p=route[i/H];atomicAdd(acc+p/K*H+i%H,__bfloat162float(down[i])*__bfloat162float(weight[p]));}}
__global__ __launch_bounds__(256) void cast_output(const float*out,BF16*y,int64_t n){int64_t i=(int64_t)blockIdx.x*256+threadIdx.x;if(i<n)y[i]=__float2bfloat16(out[i]);}
struct GroupParameters{
 std::vector<cublasOperation_t>transa,transb;std::vector<int> rows,cols,reduction,lda,ldb,ldc,size;
 std::vector<float>alpha,beta;std::vector<int64_t>pointers_count; int active_count=0;
 std::vector<void*> a,b,c;
 void reserve(int n){transa.assign(n,CUBLAS_OP_T);transb.assign(n,CUBLAS_OP_N);rows.assign(n,1);cols.assign(n,0);reduction.assign(n,0);lda.assign(n,0);ldb.assign(n,0);ldc.assign(n,0);size.assign(n,1);alpha.assign(n,1.f);beta.assign(n,0.f);a.resize(n);b.resize(n);c.resize(n);}
 void exec(cublasHandle_t handle,const int64_t*pa,const int64_t*pb,void*const*c)const{
  auto A=(const void*const*)pa;auto B=(const void*const*)pb;
  if(rows.empty())return;
  blas_ok(cublasGemmGroupedBatchedEx(handle,transa.data(),transb.data(),rows.data(),cols.data(),reduction.data(),alpha.data(),A,CUDA_R_16BF,lda.data(),B,CUDA_R_16BF,ldb.data(),beta.data(),c,CUDA_R_16BF,ldc.data(),active_count,size.data(),CUBLAS_COMPUTE_32F),"group BF16");}
};
void single(cublasHandle_t handle,const BF16*x,const BF16*w,int rows,int out,int red,BF16*y){
 float a=1.f,b=0.f;
 blas_ok(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,out,rows,red,&a,w,CUDA_R_16BF,red,x,CUDA_R_16BF,red,&b,y,CUDA_R_16BF,out,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT),"shared BF16");
}
}

torch::Tensor grouped_forward(torch::Tensor x,torch::Tensor routes,torch::Tensor sorted_expert_ids,
 torch::Tensor weights,torch::Tensor counts_cpu,torch::Tensor w1,torch::Tensor w2,torch::Tensor w1s,torch::Tensor w2s){
 TORCH_CHECK(x.is_contiguous()&&routes.numel()==x.size(0)*K,"geometry");
 TORCH_CHECK(counts_cpu.device().is_cpu(),"counts metadata must be host-resident");
 TORCH_CHECK(counts_cpu.scalar_type()==torch::kLong||counts_cpu.scalar_type()==torch::kInt,"counts type");
 int n=routes.numel(),tokens=x.size(0);
 auto stream=at::cuda::getCurrentCUDAStream();auto handle=at::cuda::getCurrentCUDABlasHandle();blas_ok(cublasSetStream(handle,stream),"stream");
 auto packed=torch::empty({n,H},x.options());gather<<<n,256,0,stream>>>((const BF16*)x.data_ptr(),routes.data_ptr<int>(),(BF16*)packed.data_ptr(),n);
 auto gu=torch::empty({n,2*I},x.options()),h=torch::empty({n,I},x.options()),down=torch::empty({n,H},x.options());
 auto hcounts=counts_cpu.reshape({E});
 // Convert once per call outside the expert loop. No route weights are permuted.
 auto pointers=torch::empty({3,E},x.options().dtype(torch::kLong));
 auto pointers2=torch::empty({3,E},x.options().dtype(torch::kLong));
 GroupParameters p[2];p[0].reserve(E);p[1].reserve(E);
 std::vector<int64_t> raw(3*E),raw2(3*E);
 int active=0,start=0;
 for(int e=0;e<E;e++){
  int count = hcounts.scalar_type()==torch::kLong?int(hcounts[e].item<int64_t>()):int(hcounts[e].item<int>());
  if(!count)continue;
  p[0].cols[active]=count;p[0].rows[active]=2*I;p[0].reduction[active]=H;p[0].lda[active]=H;p[0].ldb[active]=H;p[0].ldc[active]=2*I;
  p[1].cols[active]=count;p[1].rows[active]=H;p[1].reduction[active]=I;p[1].lda[active]=I;p[1].ldb[active]=I;p[1].ldc[active]=H;
  p[0].a[active]=(BF16*)w1.data_ptr()+(int64_t)e*2*I*H;p[0].b[active]=(BF16*)packed.data_ptr()+start*H;p[0].c[active]=(BF16*)gu.data_ptr()+start*2*I;
  p[1].a[active]=(BF16*)w2.data_ptr()+(int64_t)e*H*I;p[1].b[active]=(BF16*)h.data_ptr()+start*I;p[1].c[active]=(BF16*)down.data_ptr()+start*H;
  active++;start+=count;
 }
 p[0].active_count=active;p[1].active_count=active;
 for(int i=0;i<active;i++){raw[i]=(int64_t)p[0].a[i];raw[E+i]=(int64_t)p[0].b[i];raw[2*E+i]=(int64_t)p[0].c[i];raw2[i]=(int64_t)p[1].a[i];raw2[E+i]=(int64_t)p[1].b[i];raw2[2*E+i]=(int64_t)p[1].c[i];}
 cuda_ok(cudaMemcpyAsync(pointers.data_ptr(),raw.data(),raw.size()*8,cudaMemcpyHostToDevice,stream),"ptr1");cuda_ok(cudaMemcpyAsync(pointers2.data_ptr(),raw2.data(),raw2.size()*8,cudaMemcpyHostToDevice,stream),"ptr2");
 cuda_ok(cudaPeekAtLastError(),"launch check");
 p[0].exec(handle,pointers.data_ptr<int64_t>(),pointers.data_ptr<int64_t>()+active,(void*const*)(pointers.data_ptr<int64_t>()+2*active));
 activation<<<(n*I+255)/256,256,0,stream>>>((const BF16*)gu.data_ptr(),(BF16*)h.data_ptr(),(int64_t)n*I);
 p[1].exec(handle,pointers2.data_ptr<int64_t>(),pointers2.data_ptr<int64_t>()+active,(void*const*)(pointers2.data_ptr<int64_t>()+2*active));
 auto acc=torch::empty({x.size(0),H},x.options().dtype(torch::kFloat));
 auto shared_gu=x.mm(w1s[0].transpose(0,1)),shared_h=torch::empty({tokens,I},x.options());
 activation<<<(tokens*I+255)/256,256,0,stream>>>((const BF16*)shared_gu.data_ptr(),(BF16*)shared_h.data_ptr(),(int64_t)tokens*I);
 auto shared_y=torch::empty({tokens,H},x.options());single(handle,(const BF16*)shared_h.data_ptr(),(const BF16*)w2s[0].data_ptr(),tokens,H,I,(BF16*)shared_y.data_ptr());
 shared_acc<<<(tokens*H+255)/256,256,0,stream>>>((const BF16*)shared_y.data_ptr(),acc.data_ptr<float>(),(int64_t)tokens*H);
 sum_f32<<<((int64_t)n*H+255)/256,256,0,stream>>>((const BF16*)down.data_ptr(),routes.data_ptr<int>(),(const BF16*)weights.data_ptr(),acc.data_ptr<float>(),(int64_t)n*H);
 auto output=torch::empty({tokens,H},x.options());cast_output<<<(tokens*H+255)/256,256,0,stream>>>(acc.data_ptr<float>(),(BF16*)output.data_ptr(),(int64_t)tokens*H);
 cuda_ok(cudaPeekAtLastError(),"last launch");return output;
 
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("grouped_forward",&grouped_forward);}
