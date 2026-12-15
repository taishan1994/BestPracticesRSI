"""Extract the exact frozen pair-epilogue types for a host-only sizeof probe."""
from pathlib import Path
import hashlib

run = Path(__file__).resolve().parent
project = run.parents[1]
cuda = (project / 'runs/r060-production-grouped-dram-profile/n192-moe_fused_silu.cu-v1').read_text()
assert hashlib.sha256(cuda.encode()).hexdigest() == 'ec5c090964fd9de04d69d60b6d05cbd7f27ad27f980ed45eb6bc1e9a7746d726'
begin = cuda.index('struct SiLuMultiplyOutput {')
end = cuda.index('using PairEpilogue =')
pair_types = cuda[begin:end]
assert pair_types.count('template <typename Shape_, typename WarpMmaOperator_>') == 1
assert 'const float gate = __bfloat162float(__float2bfloat16(pair[0]));' in pair_types
assert 'const float up = __bfloat162float(__float2bfloat16(pair[1]));' in pair_types
prefix = '''// Host-only size probe; no kernel launch. Pair types are exact R060 frozen text.
#include <cstdio>
#include <cuda_runtime.h>
#include "cutlass/gemm/device/gemm_grouped.h"
#include "cutlass/gemm/kernel/default_gemm_grouped.h"
using BF16 = cutlass::bfloat16_t;
'''
suffix = '''
template <int RawN>
struct Types {
  using Shape = cutlass::gemm::GemmShape<128, RawN, 32>;
  using Default = cutlass::gemm::device::GemmGrouped<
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
  using Pair = PairReducingEpilogue<Shape, typename Default::BaseKernel::Mma::Operator>;
  using PairKernel = cutlass::gemm::kernel::GemmGrouped<
      typename Default::BaseKernel::Mma, Pair,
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
      "N=%d threads=%d accum_bytes_per_thread=%zu ordinary_shared=%zu pair_shared=%zu\\n",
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
    std::fprintf(stderr, "device count/error: %d %s\\n", count, cudaGetErrorString(status));
    return 2;
  }
  int shared_optin = 0, registers_per_sm = 0, sms = 0;
  if (cudaDeviceGetAttribute(&shared_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0) != cudaSuccess ||
      cudaDeviceGetAttribute(&registers_per_sm, cudaDevAttrMaxRegistersPerMultiprocessor, 0) != cudaSuccess ||
      cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0) != cudaSuccess) {
    return 3;
  }
  std::printf("device0_sharedMemPerBlockOptin=%d regsPerSM=%d SMs=%d\\n",
              shared_optin, registers_per_sm, sms);
  return 0;
}
'''
text = prefix + pair_types + suffix
assert text[text.index('struct SiLuMultiplyOutput {'): len(prefix) + len(pair_types)] == pair_types
assert text.count(pair_types) == 1
assert text.endswith(suffix)
path = run / 'type_layout_probe_v5.cu'
assert not path.exists()
path.write_text(text)
print(path)
print('sha256', hashlib.sha256(path.read_bytes()).hexdigest())
