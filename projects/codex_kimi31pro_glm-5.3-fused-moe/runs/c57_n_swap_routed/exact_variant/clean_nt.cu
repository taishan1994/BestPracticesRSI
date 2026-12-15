// Transposed same math: X^T[K,R] is column-major; C[N,R] is row-major.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublas_v2.h>
#include <vector>
namespace {
void ck(cudaError_t e,const char*name){TORCH_CHECK(e==cudaSuccess,name,cudaGetErrorString(e));}
}
torch::Tensor transposed(torch::Tensor x,torch::Tensor w,std::vector<int64_t>counts){
 TORCH_CHECK(x.is_cuda()&&w.is_cuda()&&x.is_contiguous()&&w.is_contiguous()&&counts.size()>0);
 int G=counts.size(),N=w.size(1),K=x.size(1),R=x.size(0);int64_t off=0;
 auto d=torch::empty({R,N},x.options()); // [R,N] row-major -> C[N,R] column-major.
 std::vector<cublasOperation_t> ta(G,CUBLAS_OP_N),tb(G,CUBLAS_OP_T);
 std::vector<int>m(G,N),n(G),k(G,K),lda(G),ldb(G,N),ldc(G,N),sz(G,1);
 std::vector<float>a(G,1.f),b(G,0.f);std::vector<int64_t>host(3*G);
 for(int g=0;g<G;g++){n[g]=counts[g];lda[g]=counts[g];host[g]=(int64_t)w.data_ptr()+(int64_t)g*N*K*2;host[G+g]=(int64_t)x.data_ptr()+off*K*2;host[2*G+g]=(int64_t)d.data_ptr()+off*N*2;off+=counts[g];}
 TORCH_CHECK(off==R,"C57 route counts mismatch");
 for(auto z:counts) TORCH_CHECK(z>0,"nonempty only");auto stream=at::cuda::getCurrentCUDAStream();
 auto ptr=torch::empty({3*G},torch::kLong).cuda();ck(cudaMemcpyAsync(ptr.data_ptr(),host.data(),host.size()*8,cudaMemcpyHostToDevice,stream),"ptr copy");
 static cublasHandle_t h;TORCH_CHECK(cublasCreate(&h)==CUBLAS_STATUS_SUCCESS,"create");TORCH_CHECK(cublasSetStream(h,stream)==CUBLAS_STATUS_SUCCESS,"stream");auto p=ptr.data_ptr<int64_t>();
 auto rc=cublasGemmGroupedBatchedEx(h,ta.data(),tb.data(),m.data(),n.data(),k.data(),a.data(),(const void*const*)(p+G),CUDA_R_16BF,ldb.data(),(const void*const*)p,CUDA_R_16BF,lda.data(),b.data(),(void*const*)(p+2*G),CUDA_R_16BF,ldc.data(),G,sz.data(),CUBLAS_COMPUTE_32F);
 TORCH_CHECK(rc==CUBLAS_STATUS_SUCCESS,"C57 grouped rc",int(rc));ck(cudaGetLastError(),"C57 launch");return d;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("transposed",&transposed);}
