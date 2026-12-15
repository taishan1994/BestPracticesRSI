#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cutlass/gemm/gemm.h>
#include <cutlass/gemm/kernel/default_gemm_grouped.h>
#include <cutlass/gemm/device/gemm_grouped.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <vector>
namespace {
using Element = cutlass::bfloat16_t;
using Layout = cutlass::layout::RowMajor;
constexpr int Alignment=8;
using OutputOp = cutlass::epilogue::thread::LinearCombination<Element, Alignment, float, float>;
using Kernel = typename cutlass::gemm::kernel::DefaultGemmGrouped<
  Element,Layout,cutlass::ComplexTransform::kNone,Alignment,
  Element,Layout,cutlass::ComplexTransform::kNone,Alignment,
  Element,Layout,float,cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,
  cutlass::gemm::GemmShape<64,64,32>,cutlass::gemm::GemmShape<32,32,32>,cutlass::gemm::GemmShape<16,8,16>,
  OutputOp,cutlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle,4,
  cutlass::gemm::kernel::GroupScheduleMode::kDeviceOnly>::GemmKernel;
using Group = cutlass::gemm::device::GemmGrouped<Kernel>;
}
torch::Tensor grouped(torch::Tensor x,torch::Tensor w,bool row_result){
 TORCH_CHECK(x.dim()==2 && w.dim()==3 && w.size(0)==1);
 int tokens=x.size(0),outputs=w.size(1),hidden=w.size(2);
 auto y=torch::empty({tokens,outputs},x.options());
 std::vector<cutlass::gemm::GemmCoord> coords={
   row_result?cutlass::gemm::GemmCoord{tokens,outputs,hidden}:cutlass::gemm::GemmCoord{outputs,tokens,hidden}};
 std::vector<int64_t> ptrs={reinterpret_cast<int64_t>(w.data_ptr()),reinterpret_cast<int64_t>(x.data_ptr()),
     reinterpret_cast<int64_t>(y.data_ptr()),reinterpret_cast<int64_t>(y.data_ptr())};
 std::vector<int64_t> lds={hidden,hidden,outputs,outputs};
 auto problems=torch::empty({3},x.options().dtype(torch::kInt));
 auto arrays=torch::empty({4},x.options().dtype(torch::kLong));
 auto strides=torch::empty({4},x.options().dtype(torch::kLong));
 cudaStream_t stream=at::cuda::getCurrentCUDAStream();
 TORCH_CHECK(cudaMemcpyAsync(problems.data_ptr(),coords.data(),sizeof(cutlass::gemm::GemmCoord),cudaMemcpyHostToDevice,stream)==cudaSuccess);
 TORCH_CHECK(cudaMemcpyAsync(arrays.data_ptr(),ptrs.data(),sizeof(int64_t)*4,cudaMemcpyHostToDevice,stream)==cudaSuccess);
 TORCH_CHECK(cudaMemcpyAsync(strides.data_ptr(),lds.data(),sizeof(int64_t)*4,cudaMemcpyHostToDevice,stream)==cudaSuccess);
typename Group::EpilogueOutputOp::Params params{1.f,0.f};
 typename Group::Arguments args{
   reinterpret_cast<cutlass::gemm::GemmCoord*>(problems.data_ptr()),1,
   Group::sufficient(coords.data(),coords.size()), params,
   reinterpret_cast<Element**>(arrays.data_ptr<int64_t>()),
   reinterpret_cast<Element**>(arrays.data_ptr<int64_t>()+1),
   reinterpret_cast<Element**>(arrays.data_ptr<int64_t>()+2),
   reinterpret_cast<Element**>(arrays.data_ptr<int64_t>()+3),
   strides.data_ptr<int64_t>(),strides.data_ptr<int64_t>()+1,
   strides.data_ptr<int64_t>()+2,strides.data_ptr<int64_t>()+3,
   coords.data()};
 Group gemm;
 size_t bytes=gemm.get_workspace_size(args);
 auto workspace=torch::empty({(int64_t)bytes+1},x.options().dtype(torch::kByte));
 auto status=gemm.initialize(args,workspace.data_ptr());
 TORCH_CHECK(status==cutlass::Status::kSuccess,"CUTLASS init ",int(status));
 status=gemm.run(stream);
 TORCH_CHECK(status==cutlass::Status::kSuccess,"CUTLASS run ",int(status));
 return y;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("grouped",&grouped);}
