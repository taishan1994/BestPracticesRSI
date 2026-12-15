#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cutlass/cutlass.h>
#include <cute/tensor.hpp>
#include <cutlass/tensor_ref.h>
#include <cutlass/epilogue/collective/default_epilogue.hpp>
#include <cutlass/gemm/group_array_problem_shape.hpp>
#include <cutlass/gemm/collective/collective_builder.hpp>
#include <cutlass/epilogue/collective/collective_builder.hpp>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/gemm_universal.hpp>
#include <cutlass/util/device_memory.h>
#include <cutlass/util/packed_stride.hpp>
#include <vector>
#include <array>

namespace {
using ProblemShape = cutlass::gemm::GroupProblemShape<cute::Shape<int,int,int>>;
using ElementAB = cutlass::bfloat16_t;
using LayoutA = cutlass::layout::RowMajor*;
using LayoutB = cutlass::layout::ColumnMajor*;
using LayoutC = cutlass::layout::RowMajor*;
using Arch = cutlass::arch::Sm120;
using Ops = cutlass::arch::OpClassTensorOp;
using Tile = cute::Shape<cute::_128,cute::_64,cute::_64>;
using Cluster = cute::Shape<cute::_1,cute::_1,cute::_1>;
using Schedule = cutlass::gemm::collective::KernelScheduleAuto;
using EpilogueSchedule = cutlass::epilogue::collective::EpilogueScheduleAuto;
using Epilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
 Arch,Ops,Tile,Cluster,cutlass::epilogue::collective::EpilogueTileAuto,
 float,float,ElementAB,LayoutC,8,ElementAB,LayoutC,8,
 EpilogueSchedule,cutlass::epilogue::fusion::LinearCombination<ElementAB,float>>::CollectiveOp;
using Mainloop = typename cutlass::gemm::collective::CollectiveBuilder<
 Arch,Ops,ElementAB,LayoutA,8,ElementAB,LayoutB,8,float,Tile,Cluster,
 cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(sizeof(typename Epilogue::SharedStorage))>,
 Schedule>::CollectiveOp;
using Kernel = cutlass::gemm::kernel::GemmUniversal<ProblemShape,Mainloop,Epilogue>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
using StrideA = typename Gemm::GemmKernel::InternalStrideA;
using StrideB = typename Gemm::GemmKernel::InternalStrideB;
using StrideC = typename Gemm::GemmKernel::InternalStrideC;
using StrideD = typename Gemm::GemmKernel::InternalStrideD;

}

torch::Tensor probe(torch::Tensor x, torch::Tensor w) {
 TORCH_CHECK(x.is_cuda()&&w.is_cuda()&&x.scalar_type()==torch::kBFloat16,"input");
 const int M=x.size(0),N=w.size(0),K=x.size(1),groups=1;
 auto y=torch::empty({M,N},x.options());
 const auto stream=at::cuda::getCurrentCUDAStream();
 auto options=x.options().dtype(torch::kLong);
 auto pa=torch::empty({1},options),pb=torch::empty({1},options),pc=torch::empty({1},options),pd=torch::empty({1},options);
 auto sa=torch::empty({3},options),sb=torch::empty({3},options),sc=torch::empty({3},options),sd=torch::empty({3},options);
 auto ps=torch::empty({3},x.options().dtype(torch::kInt));
 const ElementAB* ah[]={reinterpret_cast<const ElementAB*>(x.data_ptr())};
 const ElementAB* bh[]={reinterpret_cast<const ElementAB*>(w.data_ptr())};
 const ElementAB* ch[]={reinterpret_cast<const ElementAB*>(y.data_ptr())};
 ElementAB* dh[]={reinterpret_cast<ElementAB*>(y.data_ptr())};
 auto stride_a=cutlass::make_cute_packed_stride(StrideA{}, {M,K,1});
 auto stride_b=cutlass::make_cute_packed_stride(StrideB{}, {N,K,1});
 auto stride_c=cutlass::make_cute_packed_stride(StrideC{}, {M,N,1});
 auto stride_d=cutlass::make_cute_packed_stride(StrideD{}, {M,N,1});
 cute::Shape<int,int,int> coordinates{M,N,K};
 cudaMemcpyAsync(ps.data_ptr(),&coordinates,sizeof(coordinates),cudaMemcpyHostToDevice,stream);
 cudaMemcpyAsync(pa.data_ptr(),ah,8,cudaMemcpyHostToDevice,stream);
 cudaMemcpyAsync(pb.data_ptr(),bh,8,cudaMemcpyHostToDevice,stream);
 cudaMemcpyAsync(pc.data_ptr(),ch,8,cudaMemcpyHostToDevice,stream);
 cudaMemcpyAsync(pd.data_ptr(),dh,8,cudaMemcpyHostToDevice,stream);
 cudaMemcpyAsync(sa.data_ptr(),&stride_a,sizeof(stride_a),cudaMemcpyHostToDevice,stream);
 cudaMemcpyAsync(sb.data_ptr(),&stride_b,sizeof(stride_b),cudaMemcpyHostToDevice,stream);
 cudaMemcpyAsync(sc.data_ptr(),&stride_c,sizeof(stride_c),cudaMemcpyHostToDevice,stream);
 cudaMemcpyAsync(sd.data_ptr(),&stride_d,sizeof(stride_d),cudaMemcpyHostToDevice,stream);
 cutlass::KernelHardwareInfo hw;hw.device_id=x.device().index();hw.sm_count=cutlass::KernelHardwareInfo::query_device_multiprocessor_count(hw.device_id);
 typename Gemm::GemmKernel::TileSchedulerArguments scheduler;
 typename Gemm::Arguments arguments;
 decltype(arguments.epilogue.thread) fusion{};
 fusion.alpha=1.0f;fusion.beta=0.0f;
 fusion.alpha_ptr_array=nullptr;fusion.beta_ptr_array=nullptr;
 arguments=typename Gemm::Arguments{
  cutlass::gemm::GemmUniversalMode::kGrouped,
  {groups,reinterpret_cast<typename ProblemShape::UnderlyingProblemShape*>(ps.data_ptr()),&coordinates},
  {reinterpret_cast<ElementAB const**>(pa.data_ptr()),reinterpret_cast<StrideA*>(sa.data_ptr()),reinterpret_cast<ElementAB const**>(pb.data_ptr()),reinterpret_cast<StrideB*>(sb.data_ptr())},
  {fusion,reinterpret_cast<const ElementAB**>(pc.data_ptr()),reinterpret_cast<StrideC*>(sc.data_ptr()),reinterpret_cast<ElementAB**>(pd.data_ptr()),reinterpret_cast<StrideD*>(sd.data_ptr())},hw,scheduler};
  Gemm gemm;
  TORCH_CHECK(gemm.can_implement(arguments)==cutlass::Status::kSuccess,"Blackwell GEMM cannot implement");
  printf("BLACKWELL_SMEM=%zu\n",size_t(Gemm::GemmKernel::SharedStorageSize));fflush(stdout);
  auto workspace=torch::empty({static_cast<int64_t>(Gemm::get_workspace_size(arguments)+1)},x.options().dtype(torch::kByte));
  auto init_status=gemm.initialize(arguments,workspace.data_ptr());
  TORCH_CHECK(init_status==cutlass::Status::kSuccess,"Blackwell initialization status=",int(init_status)," bytes=",uint64_t(Gemm::get_workspace_size(arguments)));
  TORCH_CHECK(gemm.run(stream)==cutlass::Status::kSuccess,"Blackwell run");
  TORCH_CHECK(cudaPeekAtLastError()==cudaSuccess,"Blackwell launch");
 return y;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("probe",&probe);}
