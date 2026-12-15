#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublas_v2.h>
#include <vector>
#include <cuda_bf16.h>
using T=__nv_bfloat16;
torch::Tensor mm(torch::Tensor packed, torch::Tensor weights, int64_t output){
 int rows=packed.size(0),K=packed.size(1),M=output;float alpha=1,beta=0;auto out=torch::empty({rows,M},packed.options());
 std::vector<void*>a,b,c;for(int i=0;i<rows;i++){a.push_back(weights.data_ptr());b.push_back((T*)packed.data_ptr()+i*K);c.push_back((T*)out.data_ptr()+i*M);}
 auto lists=torch::empty({3,rows},packed.options().dtype(torch::kLong));std::vector<int64_t>v(3*rows);
 for(int i=0;i<rows;i++){v[i]=(int64_t)a[i];v[rows+i]=(int64_t)b[i];v[2*rows+i]=(int64_t)c[i];}
 cudaMemcpyAsync(lists.data_ptr(),v.data(),v.size()*sizeof(int64_t),cudaMemcpyHostToDevice,at::cuda::getCurrentCUDAStream());
 auto p=(const void*const*)lists.data_ptr();cudaDeviceSynchronize();
 auto handle=at::cuda::getCurrentCUDABlasHandle();
 cublasOperation_t ta=CUBLAS_OP_T,tb=CUBLAS_OP_N;
 auto s=cublasGemmGroupedBatchedEx(handle,&ta,&tb,&M,&rows,&K,&alpha,p,CUDA_R_16BF,&K,p+rows,CUDA_R_16BF,&K,&beta,(void*const*)(p+2*rows),CUDA_R_16BF,&M,1,&rows,CUBLAS_COMPUTE_32F);
 TORCH_CHECK(s==CUBLAS_STATUS_SUCCESS,int(s));cudaDeviceSynchronize();return out;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("mm",&mm);}
