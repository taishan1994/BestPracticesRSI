#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <vector>

namespace {
using BF16=__nv_bfloat16;
constexpr int E=256,H=4096,I=2048,K=8;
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

// Each entry is a different real expert problem. cuBLAS uses column-major
// ((W^T)*X), which is physically the same row-major output as X*W^T.
void grouped_gemm_blas(cudaStream_t stream,int groups,int output_width,int reduction,
 const std::vector<int>&rows,const std::vector<const void*>&a,const std::vector<const void*>&b,const std::vector<void*>&c){
 TORCH_CHECK(groups>0 && int(rows.size())==groups && int(a.size())==groups && int(b.size())==groups && int(c.size())==groups,"metadata");
 static std::vector<int64_t> pointers(3*E);
 static std::vector<int> m,n,k,lda,ldb,ldc,alpha_i,beta_i;
 static std::vector<float> alpha,beta;
 static std::vector<int> batch;
 static std::vector<cublasOperation_t> opa,opb;
 m.resize(groups);n.resize(groups);k.resize(groups);lda.resize(groups);ldb.resize(groups);ldc.resize(groups);alpha.resize(groups);beta.resize(groups);batch.resize(groups);opa.resize(groups);opb.resize(groups);
 for(int i=0;i<groups;i++){
  pointers[i]=reinterpret_cast<int64_t>(b[i]);pointers[groups+i]=reinterpret_cast<int64_t>(a[i]);pointers[2*groups+i]=reinterpret_cast<int64_t>(c[i]);
  m[i]=output_width;n[i]=rows[i];k[i]=reduction;lda[i]=ldb[i]=reduction;ldc[i]=output_width;alpha[i]=1;beta[i]=0;batch[i]=1;opa[i]=CUBLAS_OP_T;opb[i]=CUBLAS_OP_N;
 }
 static auto pointers_device=torch::empty({3*E},torch::dtype(torch::kLong).device(torch::kCUDA));
 cuda_ok(cudaMemcpyAsync(pointers_device.data_ptr(),pointers.data(),groups*3*sizeof(int64_t),cudaMemcpyHostToDevice,stream),"pointer data");
 static cublasHandle_t handle;
 if(!handle)TORCH_CHECK(cublasCreate(&handle)==CUBLAS_STATUS_SUCCESS,"cuBLAS create");
 TORCH_CHECK(cublasSetStream(handle,stream)==CUBLAS_STATUS_SUCCESS,"cuBLAS stream");
 auto rc=cublasGemmGroupedBatchedEx(handle,opa.data(),opb.data(),m.data(),n.data(),k.data(),alpha.data(),
  reinterpret_cast<const void*const*>(pointers_device.data_ptr<int64_t>()),CUDA_R_16BF,lda.data(),
  reinterpret_cast<const void*const*>(pointers_device.data_ptr<int64_t>()+groups),CUDA_R_16BF,ldb.data(),beta.data(),
  reinterpret_cast<void*const*>(pointers_device.data_ptr<int64_t>()+2*groups),CUDA_R_16BF,ldc.data(),groups,batch.data(),CUBLAS_COMPUTE_32F);
 TORCH_CHECK(rc==CUBLAS_STATUS_SUCCESS,"cuBLAS grouped: ",int(rc));
 cuda_ok(cudaPeekAtLastError(),"cuBLAS kernel");
}
}

torch::Tensor forward(torch::Tensor x,torch::Tensor routes,torch::Tensor count_cpu,torch::Tensor weights,
 torch::Tensor w1,torch::Tensor w2,torch::Tensor w1s,torch::Tensor w2s){
 int64_t tokens=x.size(0),nroutes=routes.numel();auto stream=at::cuda::getCurrentCUDAStream();
 TORCH_CHECK(x.is_cuda()&&x.dtype()==torch::kBFloat16&&x.is_contiguous()&&routes.numel()==tokens*K,"input contract");
 TORCH_CHECK(count_cpu.device().is_cpu()&&count_cpu.scalar_type()==torch::kInt&&count_cpu.numel()==E,"counts");
 auto packed=torch::empty({nroutes,H},x.options());
 gather_order<<<nroutes,256,0,stream>>>((const BF16*)x.data_ptr(),routes.data_ptr<int>(),(BF16*)packed.data_ptr(),nroutes);
 auto gu=torch::empty({nroutes,2*I},x.options()),hidden=torch::empty({nroutes,I},x.options()),down=torch::empty({nroutes,H},x.options());
 const int*counts=count_cpu.data_ptr<int>();std::vector<int>rows,expert_ids,offsets;rows.reserve(E);expert_ids.reserve(E);offsets.reserve(E);
 int64_t cursor=0;
 for(int e=0;e<E;e++){if(counts[e]>0){rows.push_back(counts[e]);expert_ids.push_back(e);offsets.push_back(cursor);}cursor+=counts[e];}
 TORCH_CHECK(cursor==nroutes,"route count mismatch");
 std::vector<const void*>a(rows.size()),b(rows.size());std::vector<void*>c;c.reserve(rows.size());
 for(int g=0;g<int(rows.size());g++){a[g]=(const BF16*)packed.data_ptr()+(int64_t)offsets[g]*H;b[g]=(const BF16*)w1.data_ptr()+(int64_t)expert_ids[g]*2*I*H;c.push_back((BF16*)gu.data_ptr()+(int64_t)offsets[g]*2*I);}
 grouped_gemm_blas(stream,rows.size(),2*I,H,rows,a,b,c);
 silu_mul<<<(nroutes*I+255)/256,256,0,stream>>>((const BF16*)gu.data_ptr(),(BF16*)hidden.data_ptr(),nroutes*I);
 c.clear();for(int g=0;g<int(rows.size());g++){a[g]=(const BF16*)hidden.data_ptr()+(int64_t)offsets[g]*I;b[g]=(const BF16*)w2.data_ptr()+(int64_t)expert_ids[g]*H*I;c.push_back((BF16*)down.data_ptr()+(int64_t)offsets[g]*H);}
 grouped_gemm_blas(stream,rows.size(),H,I,rows,a,b,c);
 auto shared_gu=torch::empty({tokens,2*I},x.options()),shared_hidden=torch::empty({tokens,I},x.options()),shared_y=torch::empty({tokens,H},x.options());std::vector<int>one{int(tokens)};
 static cudaStream_t shared_stream=nullptr;
 if(!shared_stream)cuda_ok(cudaStreamCreateWithFlags(&shared_stream,cudaStreamNonBlocking),"create shared stream");
 static cudaEvent_t begin_shared=nullptr;
 if(!begin_shared)cuda_ok(cudaEventCreateWithFlags(&begin_shared,cudaEventDisableTiming),"begin shared event");
 static cudaEvent_t finish_shared=nullptr;
 if(!finish_shared)cuda_ok(cudaEventCreateWithFlags(&finish_shared,cudaEventDisableTiming),"finish shared event");
 // Serialize shared input production on the main stream, then overlap it
 // with the independent routed GEMM chain before the weighted reduction.
 cuda_ok(cudaEventRecord(begin_shared,stream),"record shared dependency");
 cuda_ok(cudaStreamWaitEvent(shared_stream,begin_shared,0),"wait shared dependency");
 grouped_gemm_blas(shared_stream,1,2*I,H,one,{x.data_ptr()},{w1s.data_ptr()},{shared_gu.data_ptr()});
 silu_mul<<<(tokens*I+255)/256,256,0,shared_stream>>>((const BF16*)shared_gu.data_ptr(),(BF16*)shared_hidden.data_ptr(),tokens*I);
 grouped_gemm_blas(shared_stream,1,H,I,one,{shared_hidden.data_ptr()},{w2s.data_ptr()},{shared_y.data_ptr()});
 cuda_ok(cudaEventRecord(finish_shared,shared_stream),"record shared join");
 cuda_ok(cudaStreamWaitEvent(stream,finish_shared,0),"join shared expert");
 auto acc=torch::empty({tokens,H},x.options().dtype(torch::kFloat));fp32_accumulate<<<(tokens*H+255)/256,256,0,stream>>>((const BF16*)shared_y.data_ptr(),acc.data_ptr<float>(),tokens*H);
 routed_accumulate<<<(nroutes*H+255)/256,256,0,stream>>>((const BF16*)down.data_ptr(),routes.data_ptr<int>(),(const BF16*)weights.data_ptr(),acc.data_ptr<float>(),nroutes*H);
 auto output=torch::empty({tokens,H},x.options());cast_to_bf16<<<(tokens*H+255)/256,256,0,stream>>>(acc.data_ptr<float>(),(BF16*)output.data_ptr(),tokens*H);
 cuda_ok(cudaPeekAtLastError(),"last launch");return output;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("forward",&forward);}
