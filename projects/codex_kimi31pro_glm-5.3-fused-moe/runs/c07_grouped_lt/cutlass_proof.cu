#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cutlass/gemm/gemm.h>
#include <cutlass/gemm/kernel/default_gemm_grouped.h>
#include <cutlass/gemm/device/gemm_grouped.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <vector>
namespace {
using Element=cutlass::bfloat16_t;
using Row=cutlass::layout::RowMajor;
using Col=cutlass::layout::ColumnMajor;
using Output=cutlass::epilogue::thread::LinearCombination<Element,8,float,float>;
using Kernel=typename cutlass::gemm::kernel::DefaultGemmGrouped<
 Element,Row,cutlass::ComplexTransform::kNone,8,
 Element,Col,cutlass::ComplexTransform::kNone,8,
 Element,Row,float,cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,
 cutlass::gemm::GemmShape<64,64,32>,cutlass::gemm::GemmShape<32,32,32>,cutlass::gemm::GemmShape<16,8,16>,
 Output,cutlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle,4,
 cutlass::gemm::kernel::GroupScheduleMode::kDeviceOnly>::GemmKernel;
using Group=cutlass::gemm::device::GemmGrouped<Kernel>;
}
torch::Tensor row_major_gemm(torch::Tensor x,torch::Tensor w){
 TORCH_CHECK(x.dim()==2&&w.dim()==2&&x.size(1)==w.size(1));
 int tokens=x.size(0),out=w.size(0),hidden=x.size(1);
 auto y=torch::empty({tokens,out},x.options());
 std::vector<cutlass::gemm::GemmCoord> problems={{tokens,out,hidden}};
 std::vector<int64_t>a={reinterpret_cast<int64_t>(x.data_ptr())},b={reinterpret_cast<int64_t>(w.data_ptr())};
 std::vector<int64_t>c={reinterpret_cast<int64_t>(y.data_ptr())},d=c;
 std::vector<int64_t>lda={x.stride(0)},ldb={w.stride(0)},ldc={y.stride(0)},ldd={y.stride(0)};
 auto stream=at::cuda::getCurrentCUDAStream();
 auto cp=[&](const std::vector<int64_t>&v){auto t=torch::empty({(int64_t)v.size()},x.options().dtype(torch::kLong));TORCH_CHECK(cudaMemcpyAsync(t.data_ptr(),v.data(),v.size()*8,cudaMemcpyHostToDevice,stream)==cudaSuccess);return t;};
 auto da=cp(a),db=cp(b),dc=cp(c),dd=cp(d),dla=cp(lda),dlb=cp(ldb),dlc=cp(ldc),dld=cp(ldd);
 auto problems_device=torch::empty({3},x.options().dtype(torch::kInt));
 TORCH_CHECK(cudaMemcpyAsync(problems_device.data_ptr(),problems.data(),sizeof(problems[0]),cudaMemcpyHostToDevice,stream)==cudaSuccess);
 typename Group::EpilogueOutputOp::Params output_params(1.f,0.f);
 typename Group::Arguments args(reinterpret_cast<cutlass::gemm::GemmCoord*>(problems_device.data_ptr()),1,
  Group::sufficient(problems.data(),1),output_params,
  reinterpret_cast<Element**>(da.data_ptr()),reinterpret_cast<Element**>(db.data_ptr()),
  reinterpret_cast<Element**>(dc.data_ptr()),reinterpret_cast<Element**>(dd.data_ptr()),
  dla.data_ptr<int64_t>(),dlb.data_ptr<int64_t>(),dlc.data_ptr<int64_t>(),dld.data_ptr<int64_t>(),problems.data());
 Group op;size_t ws=op.get_workspace_size(args);
 auto workspace=torch::empty({int64_t(ws+1)},x.options().dtype(torch::kByte));
 auto st=op.initialize(args,workspace.data_ptr());
 TORCH_CHECK(st==cutlass::Status::kSuccess,"init",int(st));
 st=op.run(stream);TORCH_CHECK(st==cutlass::Status::kSuccess,"run",int(st));
 TORCH_CHECK(cudaGetLastError()==cudaSuccess);
 return y;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("row_major_gemm",&row_major_gemm);}
