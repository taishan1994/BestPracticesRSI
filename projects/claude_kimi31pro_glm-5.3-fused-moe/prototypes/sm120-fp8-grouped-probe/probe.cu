#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

#include "cute/tensor.hpp"
#include "cutlass/epilogue/dispatch_policy.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/gemm/kernel/tile_scheduler_params.h"
#include "cutlass/util/packed_stride.hpp"

namespace {

using ElementA = cutlass::float_e4m3_t;
using ElementB = ElementA;
using ElementD = cutlass::bfloat16_t;
using MmaTileShape_MNK = cute::Shape<cute::_128, cute::_128, cute::_128>;
using ClusterShape_MNK = cute::Shape<cute::_1, cute::_1, cute::_1>;
// One scale per weight row and per B row for each 128 reduction elements.
// K-major scale storage follows the actual quantized row-major tensors.
using ScaleConfig = cutlass::detail::Sm120BlockwiseScaleConfig<
    1, 1, 128, cute::UMMA::Major::K, cute::UMMA::Major::K>;
using LayoutSFA = decltype(ScaleConfig::deduce_layoutSFA());
using LayoutSFB = decltype(ScaleConfig::deduce_layoutSFB());
using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
    cutlass::arch::Sm120, cutlass::arch::OpClassTensorOp,
    MmaTileShape_MNK, ClusterShape_MNK,
    cutlass::epilogue::collective::EpilogueTileAuto,
    float, float,
    ElementD, cutlass::layout::RowMajor *, 8,
    ElementD, cutlass::layout::RowMajor *, 8,
    cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;
using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
    cutlass::arch::Sm120, cutlass::arch::OpClassTensorOp,
    ElementA, cute::tuple<cutlass::layout::RowMajor *, LayoutSFA *>, 16,
    ElementB, cute::tuple<cutlass::layout::ColumnMajor *, LayoutSFB *>, 16,
    float, MmaTileShape_MNK, ClusterShape_MNK,
    cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
        sizeof(typename CollectiveEpilogue::SharedStorage))>,
    cutlass::gemm::KernelScheduleSm120Blockwise>::CollectiveOp;
using ProblemShape = cutlass::gemm::GroupProblemShape<cute::Shape<int, int, int>>;
using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
    ProblemShape, CollectiveMainloop, CollectiveEpilogue, void>;
using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
using StrideA = typename Gemm::GemmKernel::InternalStrideA;
using StrideB = typename Gemm::GemmKernel::InternalStrideB;
using StrideC = typename Gemm::GemmKernel::InternalStrideC;
using StrideD = typename Gemm::GemmKernel::InternalStrideD;
using UnderlyingProblemShape = typename ProblemShape::UnderlyingProblemShape;
static_assert(cute::is_same_v<typename Gemm::GemmKernel::CollectiveMainloop::InternalLayoutSFA,
                              LayoutSFA>);
static_assert(cute::is_same_v<typename Gemm::GemmKernel::CollectiveMainloop::InternalLayoutSFB,
                              LayoutSFB>);
static_assert(sizeof(UnderlyingProblemShape) == 3 * sizeof(int));

void check_status(cutlass::Status status, const char* stage) {
  TORCH_CHECK(status == cutlass::Status::kSuccess, stage,
              " returned CUTLASS status ", static_cast<int>(status));
}

std::vector<torch::Tensor> probe_grouped(
    const torch::Tensor& a_q, const torch::Tensor& a_scales,
    const std::vector<torch::Tensor>& b_q,
    const std::vector<torch::Tensor>& b_scales,
    bool supply_host_problem_shapes) {
  const c10::cuda::CUDAGuard guard(a_q.device());
  TORCH_CHECK(a_q.is_cuda() && a_q.is_contiguous() &&
              a_q.scalar_type() == at::ScalarType::Float8_e4m3fn && a_q.dim() == 3);
  TORCH_CHECK(a_scales.is_cuda() && a_scales.is_contiguous() &&
              a_scales.scalar_type() == at::kFloat && a_scales.device() == a_q.device());
  const int groups = static_cast<int>(a_q.size(0));
  const int m = static_cast<int>(a_q.size(1));
  const int k = static_cast<int>(a_q.size(2));
  TORCH_CHECK(groups == static_cast<int>(b_q.size()) && groups > 0 &&
              groups == static_cast<int>(b_scales.size()));
  TORCH_CHECK(m > 0 && m % 128 == 0 && k > 0 && k % 128 == 0);
  TORCH_CHECK(a_scales.sizes() == std::vector<int64_t>({groups, m, k / 128}));

  std::vector<UnderlyingProblemShape> host_problems;
  std::vector<StrideA> host_stride_a;
  std::vector<StrideB> host_stride_b;
  std::vector<StrideC> host_stride_c;
  std::vector<StrideD> host_stride_d;
  std::vector<LayoutSFA> host_layout_sfa;
  std::vector<LayoutSFB> host_layout_sfb;
  std::vector<ElementA const*> host_a;
  std::vector<float const*> host_sfa;
  std::vector<ElementB const*> host_b;
  std::vector<float const*> host_sfb;
  std::vector<ElementD const*> host_c;
  std::vector<ElementD*> host_d;
  host_problems.reserve(groups);
  host_stride_a.reserve(groups);
  host_stride_b.reserve(groups);
  host_stride_c.reserve(groups);
  host_stride_d.reserve(groups);
  host_layout_sfa.reserve(groups);
  host_layout_sfb.reserve(groups);
  host_a.reserve(groups);
  host_sfa.reserve(groups);
  host_b.reserve(groups);
  host_sfb.reserve(groups);
  host_c.reserve(groups);
  host_d.reserve(groups);
  std::vector<torch::Tensor> outputs;
  outputs.reserve(groups);
  const auto output_options = torch::TensorOptions()
      .dtype(at::kBFloat16).device(a_q.device());
  for (int e = 0; e < groups; ++e) {
    TORCH_CHECK(b_q[e].is_cuda() && b_q[e].is_contiguous() &&
                b_q[e].scalar_type() == at::ScalarType::Float8_e4m3fn &&
                b_q[e].dim() == 2 && b_q[e].device() == a_q.device());
    const int n = static_cast<int>(b_q[e].size(0));
    TORCH_CHECK(b_q[e].size(1) == k);
    TORCH_CHECK(b_scales[e].is_cuda() && b_scales[e].is_contiguous() &&
                b_scales[e].scalar_type() == at::kFloat &&
                b_scales[e].sizes() == std::vector<int64_t>({n, k / 128}));
    host_problems.push_back({m, n, k});
    host_stride_a.push_back(cutlass::make_cute_packed_stride(
        StrideA{}, cute::make_shape(m, k, 1)));
    host_stride_b.push_back(cutlass::make_cute_packed_stride(
        StrideB{}, cute::make_shape(n, k, 1)));
    host_stride_c.push_back(cutlass::make_cute_packed_stride(
        StrideC{}, cute::make_shape(m, n, 1)));
    host_stride_d.push_back(cutlass::make_cute_packed_stride(
        StrideD{}, cute::make_shape(m, n, 1)));
    host_layout_sfa.push_back(ScaleConfig::tile_atom_to_shape_SFA(
        cute::make_shape(m, n, k, 1)));
    host_layout_sfb.push_back(ScaleConfig::tile_atom_to_shape_SFB(
        cute::make_shape(m, n, k, 1)));
    host_a.push_back(reinterpret_cast<ElementA const*>(a_q.data_ptr()) +
                     static_cast<int64_t>(e) * m * k);
    host_sfa.push_back(a_scales.data_ptr<float>() +
                       static_cast<int64_t>(e) * m * (k / 128));
    host_b.push_back(reinterpret_cast<ElementB const*>(b_q[e].data_ptr()));
    host_sfb.push_back(b_scales[e].data_ptr<float>());
    outputs.push_back(torch::empty({n, m}, output_options));
    host_c.push_back(reinterpret_cast<ElementD const*>(outputs.back().data_ptr()));
    host_d.push_back(reinterpret_cast<ElementD*>(outputs.back().data_ptr()));
  }

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  std::vector<torch::Tensor> metadata;
  auto upload = [&](const void* source, int64_t bytes) -> void* {
    TORCH_CHECK(bytes > 0);
    metadata.push_back(torch::empty({bytes}, torch::TensorOptions()
        .dtype(at::kByte).device(a_q.device())));
    void* destination = metadata.back().data_ptr();
    C10_CUDA_CHECK(cudaMemcpyAsync(destination, source, bytes,
                                   cudaMemcpyHostToDevice, stream));
    return destination;
  };
  auto* device_problems = static_cast<UnderlyingProblemShape*>(upload(
      host_problems.data(), groups * sizeof(UnderlyingProblemShape)));
  auto* d_a = static_cast<StrideA*>(upload(host_stride_a.data(), groups * sizeof(StrideA)));
  auto* d_b = static_cast<StrideB*>(upload(host_stride_b.data(), groups * sizeof(StrideB)));
  auto* d_c = static_cast<StrideC*>(upload(host_stride_c.data(), groups * sizeof(StrideC)));
  auto* d_d = static_cast<StrideD*>(upload(host_stride_d.data(), groups * sizeof(StrideD)));
  auto* l_sfa = static_cast<LayoutSFA*>(upload(host_layout_sfa.data(), groups * sizeof(LayoutSFA)));
  auto* l_sfb = static_cast<LayoutSFB*>(upload(host_layout_sfb.data(), groups * sizeof(LayoutSFB)));
  auto* p_a = static_cast<ElementA const**>(upload(host_a.data(), groups * sizeof(ElementA*)));
  auto* p_b = static_cast<ElementB const**>(upload(host_b.data(), groups * sizeof(ElementB*)));
  auto* p_sfa = static_cast<float const**>(upload(host_sfa.data(), groups * sizeof(float*)));
  auto* p_sfb = static_cast<float const**>(upload(host_sfb.data(), groups * sizeof(float*)));
  auto* p_c = static_cast<ElementD const**>(upload(host_c.data(), groups * sizeof(ElementD*)));
  auto* p_d = static_cast<ElementD**>(upload(host_d.data(), groups * sizeof(ElementD*)));

  cutlass::KernelHardwareInfo hw_info;
  hw_info.device_id = a_q.get_device();
  hw_info.sm_count = cutlass::KernelHardwareInfo::query_device_multiprocessor_count(hw_info.device_id);
  typename Gemm::GemmKernel::TileSchedulerArguments scheduler;
  scheduler.raster_order = cutlass::gemm::kernel::detail::RasterOrderOptions::AlongN;
  typename Gemm::Arguments arguments;
  decltype(arguments.epilogue.thread) fusion_args;
  fusion_args.alpha = 1.0f;
  fusion_args.beta = 0.0f;
  fusion_args.alpha_ptr = nullptr;
  fusion_args.beta_ptr = nullptr;
  fusion_args.alpha_ptr_array = nullptr;
  fusion_args.beta_ptr_array = nullptr;
  fusion_args.dAlpha = {cute::_0{}, cute::_0{}, 0};
  fusion_args.dBeta = {cute::_0{}, cute::_0{}, 0};
  const UnderlyingProblemShape* host_problem_ptr =
      supply_host_problem_shapes ? host_problems.data() : nullptr;
  arguments = {
      cutlass::gemm::GemmUniversalMode::kGrouped,
      {groups, device_problems, host_problem_ptr},
      {p_a, d_a, p_b, d_b, p_sfa, l_sfa, p_sfb, l_sfb},
      {fusion_args, p_c, d_c, p_d, d_d},
      hw_info, scheduler};
  check_status(Gemm::can_implement(arguments), "can_implement");
  const int64_t workspace_bytes = static_cast<int64_t>(Gemm::get_workspace_size(arguments));
  TORCH_CHECK(workspace_bytes > 0, "expected a native TMA descriptor workspace");
  auto workspace = torch::empty({workspace_bytes}, torch::TensorOptions()
      .dtype(at::kByte).device(a_q.device()));
  Gemm gemm;
  check_status(gemm.initialize(arguments, workspace.data_ptr(), stream), "initialize");
  // Only this standalone correctness probe synchronizes metadata uploads and the
  // returned outputs. No timing or host metadata removal claim is made here.
  C10_CUDA_CHECK(cudaStreamSynchronize(stream));
  check_status(gemm.run(stream), "run");
  C10_CUDA_CHECK(cudaGetLastError());
  C10_CUDA_CHECK(cudaStreamSynchronize(stream));
  return outputs;
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("probe_grouped", &probe_grouped,
        "Heterogeneous SM120 FP8 blockwise grouped numerical probe");
}
