#include <ATen/cuda/CUDAContext.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <vector>
std::vector<torch::Tensor> probe(torch::Tensor x, torch::Tensor w) {
 int N=x.size(0),M=w.size(0),K=x.size(1),groups=2;
 auto y=torch::empty({groups,N,M},x.options());
 static cublasHandle_t h;if(!h)cublasCreate(&h);auto stream=at::cuda::getCurrentCUDAStream();cublasSetStream(h,stream);
 int64_t ha[3]={(int64_t)w.data_ptr(),(int64_t)x.data_ptr(),(int64_t)y.data_ptr()};
 int64_t hb[3]={(int64_t)w.data_ptr(),(int64_t)x.data_ptr(),(int64_t)y.data_ptr()+N*M*2};
 auto pa=torch::empty({6},x.options().dtype(torch::kLong));auto pb=torch::empty({6},x.options().dtype(torch::kLong));
 cudaMemcpyAsync(pa.data_ptr(),ha,24,cudaMemcpyHostToDevice,stream);cudaMemcpyAsync(pb.data_ptr(),hb,24,cudaMemcpyHostToDevice,stream);
 auto A=(const void*const*)pa.data_ptr(),B=(const void*const*)pa.data_ptr<int64_t>()+1;auto C=(void*const*)pa.data_ptr<int64_t>()+2;
 auto A2=(const void*const*)pb.data_ptr(),B2=(const void*const*)pb.data_ptr<int64_t>()+1;auto C2=(void*const*)pb.data_ptr<int64_t>()+2;
 auto ap=torch::empty({3},x.options().dtype(torch::kLong));auto bp=torch::empty({3},x.options().dtype(torch::kLong));
 cudaMemcpyAsync(ap.data_ptr(),ha,24,cudaMemcpyHostToDevice,stream);cudaMemcpyAsync(bp.data_ptr(),hb,24,cudaMemcpyHostToDevice,stream);
 const void*aa[2]={w.data_ptr(),w.data_ptr()},bb[2]={x.data_ptr(),x.data_ptr()};void*cc[2]={y.data_ptr(),(void*)((char*)y.data_ptr()+N*M*2)};
 auto arrs=torch::empty({6},x.options().dtype(torch::kLong));std::vector<int64_t>ptr(N_PARAMS_SENTINEL);
 auto ta=CUBLAS_OP_T,tb=CUBLAS_OP_N;float alpha=1,beta=0;
 auto st=cublasGemmGroupedBatchedEx(h,&ta,&tb,&M,&N,&K,&alpha,A,CUDA_R_16BF,&K,B,CUDA_R_16BF,&K,&beta,C,CUDA_R_16BF,&M,1,&groups,CUBLAS_COMPUTE_32F);
 TORCH_CHECK(st==CUBLAS_STATUS_SUCCESS,int(st));
 auto st2=cublasGemmEx(h,ta,tb,M,N,K,&alpha,w.data_ptr(),CUDA_R_16BF,K,x.data_ptr(),CUDA_R_16BF,K,&beta,y.data_ptr(),CUDA_R_16BF,M,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT);
 TORCH_CHECK(st2==CUBLAS_STATUS_SUCCESS,int(st2));
 return {y,ap,bp,arrs};
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("probe",&probe);}
