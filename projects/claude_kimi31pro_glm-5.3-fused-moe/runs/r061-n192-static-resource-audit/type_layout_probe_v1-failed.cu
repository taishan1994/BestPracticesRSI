// Host-only sizeof/type audit. Does not instantiate or launch either grouped kernel.
#include <cstdio>
#include <cuda_runtime.h>
#include "cutlass/gemm/device/gemm_grouped.h"
#include "cutlass/gemm/kernel/default_gemm_grouped.h"

using BF16 = cutlass::bfloat16_t;
struct SiLuShapeOnly {
  using ElementOutput = BF16;
  using ElementAccumulator = float;
  using ElementCompute = float;
  static int const kCount = 2;
  struct Params {};
  CUTLASS_DEVICE bool is_source_needed() const { return false; }
};

template <int RawN>
struct Types {
  using Shape = cutlass::gemm::GemmShape<128, RawN, 32>;
  using Default = cutlass::gemm::device::GroupedGemm<
      typename cutlass::gemm::kernel::DefaultGemmGrouped<
          BF16, cutlass::layout::ColumnMajor, cutlass::ComplexTransform::kNone, 8,
          BF16, cutlass::layout::ColumnMajor, cutlass::ComplexTransform::kNone, 8,
          BF16, cutlass::layout::ColumnMajor, float,
          cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, Shape,
          cutlass::gemm::GemmShape<64, 64, 32>,
          cutlass::gemm::GemmShape<16, 8, 16>,
          cutlass::epilogue::thread::LinearCombination<BF16, 8, float, float>,
          cutlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle, 4,
          cutlass::gemm::kernel::GroupScheduleMode::kDeviceOnly>::GemmKernel>;
  struct PairShapeOnly {
    using Shape = typename Types::Shape;
    using WarpMmaOperator = typename Default::BaseKernel::Mma::Operator;
    using SharedStorage = struct {};
    using OutputOp = SiLuShapeOnly;
  };
  using PairKernel = cutlass::gemm::kernel::GemmGrouped<
      typename Default::BaseKernel::Mma, PairShapeOnly,
      cutlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle,
      cutlass::gemm::kernel::GroupScheduleMode::kDeviceOnly, true>;
  using PairGrouped = cutlass::gemm::device::GemmGrouped<PairKernel>;
};

template <int N>
void report() {
  using T = Types<N>;
  using Ordinary = typename T::Default::BaseKernel;
  using Pair = typename T::PairGrouped::BaseKernel;
  static_assert(Ordinary::kThreadCount == 128 * N / (64 * 64) * 32,
                "Unexpected warp grid arithmetic");
  std::printf(
      "N=%d threads=%d accum_bytes_per_thread=%zu ordinary_shared=%zu pair_shared=%zu\n",
      N, Ordinary::kThreadCount,
      sizeof(typename Ordinary::Mma::Policy::Operator::FragmentC),
      sizeof(typename Ordinary::SharedStorage), sizeof(typename Pair::SharedStorage));
}

int main() {
  // No Model, weight allocation, grouped launch, forward or timing is performed.
  report<128>();
  report<192>();
  int count = 0;
  cudaError_t status = cudaGetDeviceCount(&count);
  if (status != cudaSuccess || count != 1) {
    std::fprintf(stderr, "device count/error: %d %s\n", count, cudaGetErrorString(status));
    return 2;
  }
  int shared_optin = 0, registers_per_sm = 0, sms = 0;
  if (cudaDeviceGetAttribute(&shared_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0) != cudaSuccess ||
      cudaDeviceGetAttribute(&registers_per_sm, cudaDevAttrMaxRegistersPerMultiprocessor, 0) != cudaSuccess ||
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0) != cudaSuccess) {
    return 3;
  }
  std::printf("device0_sharedMemPerBlockOptin=%d regsPerSM=%d SMs=%d\n",
              shared_optin, registers_per_sm, sms);
  return 0;
}
