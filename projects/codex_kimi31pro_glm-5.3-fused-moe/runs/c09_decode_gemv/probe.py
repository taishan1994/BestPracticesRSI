import torch,time
from torch.utils.cpp_extension import load_inline
src=r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublas_v2.h>
#include <vector>
/* Diagnostic only: one actual vector per selected route, not a prebuilt MoE */
torch::Tensor batch_gemv(torch::Tensor x,torch::Tensor w,torch::Tensor ids,torch::Tensor pointer) {
 const int routes = ids.numel(), m=w.size(1), k=w.size(2);
 auto out = torch::empty({routes,m},x.options());
 auto a=torch::empty({routes,3},x.options().dtype(torch::kInt64));
 std::vector<int64_t> vals(routes*3);
 for(int i=0;i<routes;i++) {
  vals[i*3]=(int64_t)w[i].data_ptr();
  vals[i*3+1]=(int64_t)x.data_ptr();
  vals[i*3+2]=(int64_t)out[i].data_ptr();
 }
 auto stream = at::cuda::getCurrentCUDAStream();
 cudaMemcpyAsync(a.data_ptr(),vals.data(),vals.size()*sizeof(int64_t),cudaMemcpyHostToDevice,stream);
 float alpha=1, beta=0; int m64=m,k64=k, one=1;
 auto h=at::cuda::getCurrentCUDABlasHandle();
 cublasOperation_t op=T(cublasOperation_t::CUBLAS_OP_T);
 auto aa=a.data_ptr<int64_t>(); auto b=aa+routes;auto c=aa+2*routes;
 auto st=cublasGemmGroupedBatchedEx(h, &op, &op, &m64,&one,&k64,&alpha, 
 (const void*const*)aa,CUDA_R_16BF,&k64,(const void*const*)b,CUDA_R_16BF,&k64,&beta,(void*const*)c,CUDA_R_16BF,&m64, routes,&one,CUBLAS_COMPUTE_32F);
 TORCH_CHECK(st==CUBLAS_STATUS_SUCCESS, "status",int(st));
 cudaStreamSynchronize(stream);
 return out;
}
'''
def synchronize(q):
 if q:torch.cuda.synchronize()
for size in [400]:
 print(torch.randn((size, size//8), device='cuda', dtype=torch.bfloat16).mean().item())
PY
# first command preparation only, no CUDA claimed
true
