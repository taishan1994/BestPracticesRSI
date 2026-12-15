// Diagnostic prototype: single-expert W1 GEMM whose B operand is INT8 high +
// 3-bit bit-plane residual, dequantized on the fly in the global->register->
// shared-memory path of CUTLASS MmaPipelined. Not a candidate kernel.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>

#include <cstdint>

#include <cutlass/cutlass.h>
#include <cutlass/numeric_types.h>
#include <cutlass/array.h>
#include <cutlass/tensor_ref.h>
#include <cutlass/matrix_shape.h>
#include <cutlass/layout/matrix.h>
#include <cutlass/arch/mma.h>
#include <cutlass/device_kernel.h>
#include <cutlass/gemm/threadblock/default_mma_core_sm80.h>
#include <cutlass/gemm/threadblock/mma_pipelined.h>
#include <cutlass/gemm/kernel/gemm.h>
#include <cutlass/gemm/threadblock/threadblock_swizzle.h>
#include <cutlass/epilogue/threadblock/default_epilogue_tensor_op.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/transform/threadblock/predicated_tile_iterator.h>
#include <cutlass/transform/threadblock/predicated_tile_access_iterator.h>
#include <cutlass/transform/threadblock/regular_tile_access_iterator.h>
#include <cutlass/transform/threadblock/regular_tile_iterator.h>
#include <cutlass/transform/threadblock/regular_tile_iterator_tensor_op.h>

namespace {

using Bf16 = cutlass::bfloat16_t;

constexpr int kBlocksPerPlane = 16;   // 16 bytes of 8-bit lanes per 128-K block
constexpr int kPackedStride = 48;     // three 16-byte planes
constexpr int kBlockK = 128;

struct alignas(16) PackedHeader {
  uint64_t hi;      // int8 [K, N], N contiguous
  uint64_t res;     // uint8 [K/128, N, 48]
  uint64_t scale;   // float32 [K/128, N]
  int64_t K;
  int64_t N;
  int64_t flags;    // 1 = rb3
};

__device__ __forceinline__ int sign_extend3(int code) {
  return code >= 4 ? code - 8 : code;
}

template <
    typename Shape_, typename Element_, typename Layout_, int AdvanceRank_,
    typename ThreadMap_, int AccessSize_>
class PackedRb3Iterator {
 public:
  using Shape = Shape_;
  using Element = Element_;
  using Layout = Layout_;
  static int const kAdvanceRank = AdvanceRank_;
  using ThreadMap = ThreadMap_;
  static int const kAccessSize = AccessSize_;

  using Index = typename Layout::Index;
  using LongIndex = typename Layout::LongIndex;
  using TensorRef = cutlass::TensorRef<Element, Layout>;
  using TensorCoord = typename Layout::TensorCoord;
  using Pointer = Element *;

  using AccessType =
      cutlass::AlignedArray<Element, AccessSize_,
                            (AccessSize_ * cutlass::sizeof_bits<Element>::value / 8)>;

  using TileAccessIterator =
      cutlass::transform::threadblock::PredicatedTileAccessIterator<
          Shape, Element, Layout, kAdvanceRank, ThreadMap, AccessType>;

  using Fragment = cutlass::Array<Element, ThreadMap::Iterations::kCount *
                                               ThreadMap::kElementsPerAccess>;
  using Mask = typename TileAccessIterator::Mask;

  class Params {
   private:
    friend PackedRb3Iterator;
    typename TileAccessIterator::Params params_;

   public:
    Params() = default;
    CUTLASS_HOST_DEVICE
    Params(Layout const &layout) : params_(layout) {}
  };

 private:
  int8_t const *hi_ = nullptr;
  uint8_t const *res_ = nullptr;
  float const *scale_ = nullptr;
  int64_t K_ = 0;
  int64_t N_ = 0;
  // K is a power of two in this probe (4096). Precompute shift/mask so the
  // per-access (k, n) recovery uses shifts instead of a runtime 64-bit
  // integer division, which costs dozens of instructions per access.
  int logK_ = 0;
  int64_t kmask_ = 0;
  TileAccessIterator address_iterator_;

 public:
  PackedRb3Iterator() = default;

  static CUTLASS_HOST_DEVICE PackedHeader header_of(Pointer pointer) {
    return *reinterpret_cast<PackedHeader const *>(pointer);
  }

  CUTLASS_DEVICE
  PackedRb3Iterator(Params const &params, Pointer pointer, TensorCoord extent,
                    int thread_id, TensorCoord const &threadblock_offset,
                    int const *indices = nullptr)
      : address_iterator_(
            params.params_,
            reinterpret_cast<Element *>(
                reinterpret_cast<int8_t *>(header_of(pointer).hi)),
            extent, thread_id, threadblock_offset, indices) {
    PackedHeader const header = header_of(pointer);
    hi_ = reinterpret_cast<int8_t const *>(header.hi);
    res_ = reinterpret_cast<uint8_t const *>(header.res);
    scale_ = reinterpret_cast<float const *>(header.scale);
    K_ = header.K;
    N_ = header.N;
    logK_ = 63 - __clzll(static_cast<unsigned long long>(K_));
    kmask_ = K_ - 1;
  }

  CUTLASS_DEVICE
  void add_pointer_offset(LongIndex pointer_offset) {
    address_iterator_.add_pointer_offset(pointer_offset);
  }

  CUTLASS_DEVICE
  void add_tile_offset(TensorCoord const &tile_offset) {
    address_iterator_.add_tile_offset(tile_offset);
  }

  CUTLASS_DEVICE
  PackedRb3Iterator &operator++() {
    // Steady-state tile advance: the load() loop leaves the access iterator at
    // the start of the next tile minus inc_advance_, exactly like the stock
    // PredicatedTileIterator, so the tile iterator must add inc_advance_.
    if (kAdvanceRank) {
      address_iterator_.add_tile_offset(TensorCoord(0, 1));
    } else {
      address_iterator_.add_tile_offset(TensorCoord(1, 0));
    }
    return *this;
  }

  CUTLASS_DEVICE
  PackedRb3Iterator operator++(int) {
    PackedRb3Iterator self(*this);
    operator++();
    return self;
  }

  CUTLASS_DEVICE
  void clear_mask(bool enable = true) { address_iterator_.clear_mask(enable); }

  CUTLASS_DEVICE
  void enable_mask() { address_iterator_.enable_mask(); }

  CUTLASS_DEVICE
  void set_mask(Mask const &mask) { address_iterator_.set_mask(mask); }

  CUTLASS_DEVICE
  void get_mask(Mask &mask) { address_iterator_.get_mask(mask); }

  CUTLASS_DEVICE
  void load(Fragment &frag) {
    AccessType *frag_ptr = reinterpret_cast<AccessType *>(&frag);
    int const kAccessesPerVector = TileAccessIterator::kAccessesPerVector;

    CUTLASS_PRAGMA_UNROLL
    for (int s = 0; s < ThreadMap::Iterations::kStrided; ++s) {
      CUTLASS_PRAGMA_UNROLL
      for (int c = 0; c < ThreadMap::Iterations::kContiguous; ++c) {
        CUTLASS_PRAGMA_UNROLL
        for (int v = 0; v < kAccessesPerVector; ++v) {
          int const idx =
              v + kAccessesPerVector * (c + s * ThreadMap::Iterations::kContiguous);
          address_iterator_.set_iteration_index(idx);
          bool const predicated = address_iterator_.valid();
          Element const *access =
              reinterpret_cast<Element const *>(address_iterator_.get());

          if (!predicated) {
            CUTLASS_PRAGMA_UNROLL
            for (int i = 0; i < AccessSize_; ++i) {
              frag_ptr[idx][i] = Element(0);
            }
          } else {
            decode_access(access, frag_ptr[idx]);
          }
          ++address_iterator_;
        }
      }
    }
  }

 private:
  CUTLASS_DEVICE
  void decode_access(Element const *access, AccessType &out) const {
    int64_t const element_offset =
        reinterpret_cast<char const *>(access) -
        reinterpret_cast<char const *>(
            reinterpret_cast<Element const *>(hi_));
    int64_t const offset = element_offset / int64_t(sizeof(Element));
    // Power-of-two K: shift/mask instead of offset / K_ (runtime 64-bit divide).
    int64_t const n = offset >> logK_;
    int64_t const k = offset & kmask_;

    uint64_t const packed_hi = *reinterpret_cast<uint64_t const *>(hi_ + offset);
    int const kb = int(k) >> 7;                       // k / kBlockK, kBlockK=128
    int const lane = (int(k) & (kBlockK - 1)) >> 3;   // (k % 128) / 8
    int64_t const res_base = (int64_t(kb) * N_ + n) * kPackedStride;
    uint8_t const *planes = res_ + res_base + lane;
    uint32_t const b0 = planes[0 * kBlocksPerPlane];
    uint32_t const b1 = planes[1 * kBlocksPerPlane];
    uint32_t const b2 = planes[2 * kBlocksPerPlane];

    float const s = scale_[int64_t(kb) * N_ + n];
    float const rs = __fdiv_rn(s, 6.0f);

    CUTLASS_PRAGMA_UNROLL
    for (int i = 0; i < 8; ++i) {
      int code = int((b0 >> i) & 1u) | (int((b1 >> i) & 1u) << 1) |
                 (int((b2 >> i) & 1u) << 2);
      int const lo = sign_extend3(code);
      int const hi_byte = int(int8_t((packed_hi >> (8 * i)) & 0xFFu));
      float const v = __fadd_rn(__fmul_rn(float(hi_byte), s),
                                __fmul_rn(float(lo), rs));
      out[i] = Element(v);
    }
  }
};

#ifndef RB3_VARIANT
#define RB3_VARIANT 1
#endif

#if RB3_VARIANT == 1
// Control: R038/R039 tile. 4 warps, 128 accum regs/thread (252 regs total).
using ThreadblockShape = cutlass::gemm::GemmShape<128, 128, 32>;
using WarpShape = cutlass::gemm::GemmShape<64, 64, 32>;
#elif RB3_VARIANT == 2
// Same CTA tile, 8 warps: 64 accum regs/thread.
using ThreadblockShape = cutlass::gemm::GemmShape<128, 128, 32>;
using WarpShape = cutlass::gemm::GemmShape<32, 64, 32>;
#elif RB3_VARIANT == 3
// Smaller M tile, 4 warps: 64 accum regs/thread, more CTAs resident.
using ThreadblockShape = cutlass::gemm::GemmShape<64, 128, 32>;
using WarpShape = cutlass::gemm::GemmShape<32, 64, 32>;
#elif RB3_VARIANT == 4
// Smallest tile, 4 warps: 32 accum regs/thread, maximum warp occupancy.
using ThreadblockShape = cutlass::gemm::GemmShape<64, 64, 32>;
using WarpShape = cutlass::gemm::GemmShape<32, 32, 32>;
#else
#error "RB3_VARIANT must be 1..4"
#endif
using InstructionShape = cutlass::gemm::GemmShape<16, 8, 16>;

using MmaCore = cutlass::gemm::threadblock::DefaultMmaCore<
    ThreadblockShape, WarpShape, InstructionShape, Bf16,
    cutlass::layout::RowMajor, Bf16, cutlass::layout::ColumnMajor, float,
    cutlass::layout::RowMajor, cutlass::arch::OpClassTensorOp, 2,
    cutlass::arch::OpMultiplyAdd>;

using IteratorA = cutlass::transform::threadblock::PredicatedTileIterator<
    cutlass::MatrixShape<ThreadblockShape::kM, ThreadblockShape::kK>, Bf16,
    cutlass::layout::RowMajor, 1, typename MmaCore::IteratorThreadMapA, 8>;

using IteratorB = PackedRb3Iterator<
    cutlass::MatrixShape<ThreadblockShape::kK, ThreadblockShape::kN>, Bf16,
    cutlass::layout::ColumnMajor, 0, typename MmaCore::IteratorThreadMapB, 8>;

using IteratorBPlain = cutlass::transform::threadblock::PredicatedTileIterator<
    cutlass::MatrixShape<ThreadblockShape::kK, ThreadblockShape::kN>, Bf16,
    cutlass::layout::ColumnMajor, 0, typename MmaCore::IteratorThreadMapB, 8>;

// MmaPipelined writes global fragments through a shared-memory iterator with
// store(); the MmaCore access-iterator alias only exposes get().
using SmemIteratorA = cutlass::transform::threadblock::RegularTileIterator<
    cutlass::MatrixShape<ThreadblockShape::kM, ThreadblockShape::kK>, Bf16,
    typename MmaCore::SmemLayoutA, 0, typename MmaCore::IteratorThreadMapA>;
using SmemIteratorB = cutlass::transform::threadblock::RegularTileIterator<
    cutlass::MatrixShape<ThreadblockShape::kK, ThreadblockShape::kN>, Bf16,
    typename MmaCore::SmemLayoutB, 1, typename MmaCore::IteratorThreadMapB>;

using Mma = cutlass::gemm::threadblock::MmaPipelined<
    typename MmaCore::Shape, IteratorA, SmemIteratorA,
    IteratorB, SmemIteratorB, float, cutlass::layout::RowMajor,
    typename MmaCore::MmaPolicy>;

using MmaPlain = cutlass::gemm::threadblock::MmaPipelined<
    typename MmaCore::Shape, IteratorA, SmemIteratorA,
    IteratorBPlain, SmemIteratorB, float,
    cutlass::layout::RowMajor, typename MmaCore::MmaPolicy>;

using OutputOp =
    cutlass::epilogue::thread::LinearCombination<Bf16, 8, float, float>;

using Epilogue = typename cutlass::epilogue::threadblock::DefaultEpilogueTensorOp<
    ThreadblockShape, typename Mma::Operator, 1, OutputOp, 8>::Epilogue;

using Swizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;
using GemmKernel = cutlass::gemm::kernel::Gemm<Mma, Epilogue, Swizzle, false>;
using GemmKernelPlain =
    cutlass::gemm::kernel::Gemm<MmaPlain, Epilogue, Swizzle, false>;

static_assert(IteratorB::Fragment::kElements ==
                  MmaCore::IteratorThreadMapB::Iterations::kCount *
                      MmaCore::IteratorThreadMapB::kElementsPerAccess,
              "fragment size mismatch");
static_assert(Mma::Shape::kK == ThreadblockShape::kK, "k-tile mismatch");

int const kSmemBytes = int(sizeof(typename GemmKernel::SharedStorage));
int const kSmemBytesPlain = int(sizeof(typename GemmKernelPlain::SharedStorage));

template <typename KernelT, typename RefB>
void launch_with(torch::Tensor x, RefB ref_B, torch::Tensor out) {
  int64_t const M = x.size(0);
  int64_t const K = x.size(1);
  int64_t const N = out.size(1);

  cutlass::gemm::GemmCoord problem_size{int(M), int(N), int(K)};
  Swizzle swizzle;
  cutlass::gemm::GemmCoord grid_shape = swizzle.get_tiled_shape(
      problem_size,
      {ThreadblockShape::kM, ThreadblockShape::kN, ThreadblockShape::kK}, 1);

  typename IteratorA::TensorRef ref_A(
      reinterpret_cast<Bf16 *>(x.data_ptr()), cutlass::layout::RowMajor(int(K)));
  using RefD = typename Epilogue::OutputTileIterator::TensorRef;
  using LayoutD = typename Epilogue::OutputTileIterator::Layout;
  RefD ref_D(reinterpret_cast<Bf16 *>(out.data_ptr()), LayoutD(int(N)));

  typename Epilogue::OutputOp::Params output_op(1.0f, 0.0f);
  typename KernelT::Params params(problem_size, grid_shape, ref_A, ref_B, ref_D,
                                  ref_D, output_op);

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  int const smem_bytes = int(sizeof(typename KernelT::SharedStorage));
  static bool configured = false;
  if (!configured) {
    if (smem_bytes >= (48 << 10)) {
      cudaError_t status = cudaFuncSetAttribute(
          cutlass::Kernel<KernelT>, cudaFuncAttributeMaxDynamicSharedMemorySize,
          smem_bytes);
      TORCH_CHECK(status == cudaSuccess, "cudaFuncSetAttribute failed: ",
                  cudaGetErrorString(status));
    }
    configured = true;
  }

  dim3 grid = swizzle.get_grid_shape(params.grid_tiled_shape);
  cutlass::Kernel<KernelT>
      <<<grid, KernelT::kThreadCount, smem_bytes, stream>>>(params);
  cudaError_t error = cudaGetLastError();
  TORCH_CHECK(error == cudaSuccess, "gemm launch failed: ",
              cudaGetErrorString(error));
}

void launch_gemm(torch::Tensor x, torch::Tensor header, torch::Tensor out) {
  int64_t const K = x.size(1);
  typename IteratorB::TensorRef ref_B(
      reinterpret_cast<Bf16 *>(header.data_ptr()),
      cutlass::layout::ColumnMajor(int(K)));
  launch_with<GemmKernel>(x, ref_B, out);
}

void launch_plain(torch::Tensor x, torch::Tensor weights, torch::Tensor out) {
  int64_t const K = x.size(1);
  typename IteratorBPlain::TensorRef ref_B(
      reinterpret_cast<Bf16 *>(weights.data_ptr()),
      cutlass::layout::ColumnMajor(int(K)));
  launch_with<GemmKernelPlain>(x, ref_B, out);
}

torch::Tensor fused_w1_gemm(torch::Tensor x, torch::Tensor header) {
  TORCH_CHECK(x.is_cuda() && header.is_cuda(), "inputs must be CUDA tensors");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16, "x must be bfloat16");
  TORCH_CHECK(header.scalar_type() == torch::kInt64, "header must be int64");
  TORCH_CHECK(header.numel() >= 6, "header too small");
  int64_t const M = x.size(0);
  auto out = torch::empty({M, 4096}, x.options());
  launch_gemm(x, header, out);
  return out;
}

void fused_w1_gemm_into(torch::Tensor x, torch::Tensor header, torch::Tensor out) {
  launch_gemm(x, header, out);
}

torch::Tensor plain_w1_gemm(torch::Tensor x, torch::Tensor weights) {
  TORCH_CHECK(x.is_cuda() && weights.is_cuda(), "inputs must be CUDA tensors");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16, "x must be bfloat16");
  TORCH_CHECK(weights.scalar_type() == torch::kBFloat16,
              "weights must be bfloat16");
  int64_t const M = x.size(0);
  auto out = torch::empty({M, 4096}, x.options());
  launch_plain(x, weights, out);
  return out;
}

void plain_w1_gemm_into(torch::Tensor x, torch::Tensor weights,
                        torch::Tensor out) {
  launch_plain(x, weights, out);
}

int64_t shared_storage_bytes() { return kSmemBytes; }
int64_t shared_storage_bytes_plain() { return kSmemBytesPlain; }

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fused_w1_gemm", &fused_w1_gemm, "fused rb3 W1 GEMM");
  m.def("fused_w1_gemm_into", &fused_w1_gemm_into, "fused rb3 W1 GEMM into");
  m.def("plain_w1_gemm", &plain_w1_gemm, "plain bf16 W1 GEMM");
  m.def("plain_w1_gemm_into", &plain_w1_gemm_into, "plain bf16 W1 GEMM into");
  m.def("shared_storage_bytes", &shared_storage_bytes, "dynamic smem bytes");
  m.def("shared_storage_bytes_plain", &shared_storage_bytes_plain,
        "dynamic smem bytes plain");
}
