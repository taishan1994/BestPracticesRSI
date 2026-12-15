// Host-only size probe; no kernel launch. Pair types are exact R060 frozen text.
#include <cstdio>
#include <cuda_runtime.h>
#include "cutlass/gemm/device/gemm_grouped.h"
#include "cutlass/gemm/kernel/default_gemm_grouped.h"
using BF16 = cutlass::bfloat16_t;
struct SiLuMultiplyOutput {
  using ElementOutput = cutlass::bfloat16_t;
  using ElementAccumulator = float;
  using ElementCompute = float;
  static int const kCount = 2;

  struct Params {
    CUTLASS_HOST_DEVICE Params(float = 1.0f, float = 0.0f) {}
  };

  CUTLASS_DEVICE explicit SiLuMultiplyOutput(Params const&) {}
  CUTLASS_DEVICE bool is_source_needed() const { return false; }
};

// Consume adjacent gate/up accumulators. A tensor-op fragment's pair mapping
// differs from the ordinary coalesced epilogue thread map, so align the iterator
// with the fragment instead of relying on PredicatedTileIterator private fields.
template <typename Shape_, typename WarpMmaOperator_>
class PairReducingEpilogue {
 public:
  using Shape = Shape_;
  using WarpMmaOperator = WarpMmaOperator_;
  using WarpShape = typename WarpMmaOperator::Shape;
  using OutputOp = SiLuMultiplyOutput;
  using AccumulatorTile = typename WarpMmaOperator::FragmentC;
  using ElementAccumulator = typename WarpMmaOperator::ElementC;
  using SharedStorage = struct {};
  static_assert(Shape::kM % WarpShape::kM == 0 &&
                Shape::kN % WarpShape::kN == 0 &&
                WarpShape::kM % 16 == 0 && WarpShape::kN % 8 == 0,
                "The pair epilogue requires whole 16x8 tensor-op tiles");
  static_assert(sizeof(AccumulatorTile) ==
                    WarpShape::kM * WarpShape::kN * sizeof(float) / 32,
                "Unexpected accumulator fragment size");

 private:
  using WarpCount = cutlass::gemm::GemmShape<
      Shape::kM / WarpShape::kM, Shape::kN / WarpShape::kN, 1>;
  static constexpr int kRowsPerLane = WarpShape::kM / 8;
  static constexpr int kColumnsPerLane = WarpShape::kN / 8;

  // This is the m16n8k16 accumulator mapping: lane q = lane / 4,
  // p = lane % 4 owns row q (+8*r) and channel 2*p (+8*c).
  struct FragmentMap {
    static constexpr int kThreads = WarpCount::kM * WarpCount::kN * 32;
    static constexpr int kElementsPerAccess = 1;
    CUTLASS_DEVICE static cutlass::layout::PitchLinearCoord initial_offset(
        int thread_idx) {
      const int warp_mn = (thread_idx / 32) % (WarpCount::kM * WarpCount::kN);
      const int lane = thread_idx % 32;
      return {(warp_mn / WarpCount::kM) * WarpShape::kN + 2 * (lane & 3),
              (warp_mn % WarpCount::kM) * WarpShape::kM + (lane >> 2)};
    }
  };
  using TileShape = cutlass::epilogue::threadblock::OutputTileShape<1, 1, 1, 1, 1>;
  using Iterations = cutlass::epilogue::threadblock::OutputTileShape<
      1, kRowsPerLane, 1, 1, 1>;
  using Delta = cutlass::epilogue::threadblock::OutputTileShape<8, 8, 1, 1, 1>;
  using ThreadMap = cutlass::epilogue::threadblock::OutputTileThreadMap<
      FragmentMap, TileShape, Iterations, Delta, TileShape>;

 public:
  using OutputTileIterator = cutlass::epilogue::threadblock::PredicatedTileIterator<
      ThreadMap, cutlass::bfloat16_t>;
  using ElementOutput = typename OutputTileIterator::Element;
  using Layout = typename OutputTileIterator::Layout;
  static_assert(sizeof(ElementOutput) == sizeof(BF16), "Unexpected output type");

  CUTLASS_DEVICE PairReducingEpilogue(SharedStorage&, int, int, int) {}

  CUTLASS_DEVICE void operator()(
      OutputOp const&, OutputTileIterator destination_iterator,
      AccumulatorTile const& accumulators, OutputTileIterator) {
    using AccumulatorPair = cutlass::Array<ElementAccumulator, 2>;
    const auto* pairs = reinterpret_cast<const AccumulatorPair*>(&accumulators);
    // Keep all original row/pair-column predicates, then shift the *addresses*
    // into the half-width D allocation. A public store traverses ThreadMap's
    // full input-column delta, so store one accumulator-pair column at a time
    // and advance by four physical hidden channels between the 8-column steps.
    destination_iterator.add_pointer_offset(
        -static_cast<int64_t>(destination_iterator.thread_start_column()) / 2);
    CUTLASS_PRAGMA_UNROLL
    for (int column = 0; column < kColumnsPerLane; ++column) {
      typename OutputTileIterator::Fragment outputs;
      CUTLASS_PRAGMA_UNROLL
      for (int row = 0; row < kRowsPerLane; ++row) {
        const auto& pair = pairs[row + kRowsPerLane * column];
        // Preserve C004's BF16 intermediate rounding before FP32 SiLU * up.
        const float gate = __bfloat162float(__float2bfloat16(pair[0]));
        const float up = __bfloat162float(__float2bfloat16(pair[1]));
        outputs[row] = ElementOutput(gate / (1.0f + expf(-gate)) * up);
      }
      destination_iterator.store(outputs);
      if (column + 1 < kColumnsPerLane) {
        destination_iterator.add_pointer_offset(4);
      }
    }
  }
};

using PairEpilogue = PairReducingEpilogue<
    cutlass::gemm::GemmShape<128, 192, 32>,
    typename GemmKernel::Mma::Operator>;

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
