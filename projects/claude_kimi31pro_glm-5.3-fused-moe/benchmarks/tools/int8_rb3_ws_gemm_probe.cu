// Diagnostic prototype R042: warp-specialized producer/consumer GEMM.
//
// The R041 register-path probe proved that per-element rb3 decode cannot hide
// under the weight stream when decode, global load and MMA run on the same
// instruction stream. This kernel moves the global load + decode into four
// dedicated producer warps and runs the BF16 tensor-core MMA in four consumer
// warps, decoupling them through a 4-stage shared-memory circular buffer
// guarded by named barriers. Fused and plain instantiations differ only in the
// A operand's global iterator, so their time difference isolates the decode.
// Not a candidate kernel; single-layer W1 aggregate probe only.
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
#include <cutlass/arch/barrier.h>
#include <cutlass/device_kernel.h>
#include <cutlass/gemm/threadblock/default_mma_core_sm80.h>
#include <cutlass/gemm/threadblock/mma_base.h>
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

constexpr int kWsStages = 4;
constexpr int kWsThreads = 256;
constexpr int kWsConsumerThreads = 128;
constexpr int kReadyBarrierBase = 0;  // user ids 0..3 -> hardware 8..11
constexpr int kEmptyBarrierBase = 4;  // user ids 4..7 -> hardware 12..15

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
    int64_t const n = offset >> logK_;
    int64_t const k = offset & kmask_;

    uint64_t const packed_hi = *reinterpret_cast<uint64_t const *>(hi_ + offset);
    int const kb = int(k) >> 7;
    int const lane = (int(k) & (kBlockK - 1)) >> 3;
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

// Weights are A: [M, K] row-major; tokens are N in a single tile at T<=128.
using ThreadblockShape = cutlass::gemm::GemmShape<128, 128, 32>;
using WarpShape = cutlass::gemm::GemmShape<64, 64, 32>;
using InstructionShape = cutlass::gemm::GemmShape<16, 8, 16>;

using MmaCore = cutlass::gemm::threadblock::DefaultMmaCore<
    ThreadblockShape, WarpShape, InstructionShape, Bf16,
    cutlass::layout::RowMajor, Bf16, cutlass::layout::ColumnMajor, float,
    cutlass::layout::RowMajor, cutlass::arch::OpClassTensorOp, 2,
    cutlass::arch::OpMultiplyAdd>;

using IteratorA = PackedRb3Iterator<
    cutlass::MatrixShape<ThreadblockShape::kM, ThreadblockShape::kK>, Bf16,
    cutlass::layout::RowMajor, 1, typename MmaCore::IteratorThreadMapA, 8>;

using IteratorAPlain = cutlass::transform::threadblock::PredicatedTileIterator<
    cutlass::MatrixShape<ThreadblockShape::kM, ThreadblockShape::kK>, Bf16,
    cutlass::layout::RowMajor, 1, typename MmaCore::IteratorThreadMapA, 8>;

using IteratorB = cutlass::transform::threadblock::PredicatedTileIterator<
    cutlass::MatrixShape<ThreadblockShape::kK, ThreadblockShape::kN>, Bf16,
    cutlass::layout::ColumnMajor, 0, typename MmaCore::IteratorThreadMapB, 8>;

using SmemIteratorA = cutlass::transform::threadblock::RegularTileIterator<
    cutlass::MatrixShape<ThreadblockShape::kM, ThreadblockShape::kK>, Bf16,
    typename MmaCore::SmemLayoutA, 0, typename MmaCore::IteratorThreadMapA>;
using SmemIteratorB = cutlass::transform::threadblock::RegularTileIterator<
    cutlass::MatrixShape<ThreadblockShape::kK, ThreadblockShape::kN>, Bf16,
    typename MmaCore::SmemLayoutB, 1, typename MmaCore::IteratorThreadMapB>;

using OutputOp =
    cutlass::epilogue::thread::LinearCombination<Bf16, 8, float, float>;

constexpr int kWarpGemmIterations =
    WarpShape::kK / InstructionShape::kK;  // two kgroups per threadblock K tile

using WsMmaBase = cutlass::gemm::threadblock::MmaBase<
    ThreadblockShape, typename MmaCore::MmaPolicy, kWsStages>;
using WarpMma = typename WsMmaBase::Operator;
using WarpIteratorA = typename WarpMma::IteratorA;
using WarpIteratorB = typename WarpMma::IteratorB;
using WarpFragmentA = typename WarpMma::FragmentA;
using WarpFragmentB = typename WarpMma::FragmentB;
using WarpFragmentC = typename WarpMma::FragmentC;

using Epilogue = typename cutlass::epilogue::threadblock::DefaultEpilogueTensorOp<
    ThreadblockShape, WarpMma, 1, OutputOp, 8>::Epilogue;

using Swizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>;

static_assert(WsMmaBase::kWarpGemmIterations == kWarpGemmIterations,
              "warp gemm iteration mismatch");
static_assert(WsMmaBase::WarpCount::kCount == 4, "expected four mma warps");
static_assert(Epilogue::kBlockThreads == kWsConsumerThreads,
              "epilogue thread count must equal consumer warps");

struct WsSharedStorage {
  union {
    typename WsMmaBase::SharedStorage main_loop;
    typename Epilogue::SharedStorage epilogue;
  };
};

template <typename AIter>
struct WsParams {
  cutlass::gemm::GemmCoord problem_size;
  cutlass::gemm::GemmCoord grid_tiled_shape;
  int swizzle_log_tile;
  typename AIter::Params params_A;
  typename AIter::TensorRef ref_A;
  typename IteratorB::Params params_B;
  typename IteratorB::TensorRef ref_B;
  typename Epilogue::OutputTileIterator::Params params_C;
  typename Epilogue::OutputTileIterator::TensorRef ref_C;
  typename Epilogue::OutputTileIterator::Params params_D;
  typename Epilogue::OutputTileIterator::TensorRef ref_D;
  typename OutputOp::Params output_op;
  int gemm_k_size;
};

template <typename AIter>
__global__ void __launch_bounds__(kWsThreads, 1)
ws_gemm_kernel(WsParams<AIter> params) {
  extern __shared__ __align__(16) char ws_smem[];
  WsSharedStorage &shared = *reinterpret_cast<WsSharedStorage *>(ws_smem);

  Swizzle swizzle;
  cutlass::gemm::GemmCoord threadblock_tile_offset =
      swizzle.get_tile_offset(params.swizzle_log_tile);

  cutlass::MatrixCoord tb_offset_A{
      threadblock_tile_offset.m() * ThreadblockShape::kM,
      threadblock_tile_offset.k() * params.gemm_k_size};
  cutlass::MatrixCoord tb_offset_B{
      threadblock_tile_offset.k() * params.gemm_k_size,
      threadblock_tile_offset.n() * ThreadblockShape::kN};

  int problem_size_k = cutlass::platform::min(
      params.problem_size.k(),
      (threadblock_tile_offset.k() + 1) * params.gemm_k_size);
  int gemm_k_iterations =
      (problem_size_k - int(tb_offset_A.column()) + ThreadblockShape::kK - 1) /
      ThreadblockShape::kK;

  bool const is_consumer = int(threadIdx.x) < kWsConsumerThreads;

  if (is_consumer) {
    //
    // Consumer role: drive the warp-level BF16 tensor-core MMA from shared
    // memory with the same kgroup read schedule as MmaPipelined/MmaMultistage.
    //
    int const thread_idx = int(threadIdx.x);
    int const warp_idx = thread_idx >> 5;
    int const lane_idx = thread_idx & 31;

    int const warp_idx_mn =
        warp_idx % (WsMmaBase::WarpCount::kM * WsMmaBase::WarpCount::kN);
    int const warp_idx_k =
        warp_idx / (WsMmaBase::WarpCount::kM * WsMmaBase::WarpCount::kN);
    int const warp_idx_m = warp_idx_mn % WsMmaBase::WarpCount::kM;
    int const warp_idx_n = warp_idx_mn / WsMmaBase::WarpCount::kM;

    WarpIteratorA warp_tile_iterator_A(
        shared.main_loop.operand_A_ref(), lane_idx);
    WarpIteratorB warp_tile_iterator_B(
        shared.main_loop.operand_B_ref(), lane_idx);
    warp_tile_iterator_A.add_tile_offset(
        {warp_idx_m, WsMmaBase::kWarpGemmIterations * warp_idx_k});
    warp_tile_iterator_B.add_tile_offset(
        {WsMmaBase::kWarpGemmIterations * warp_idx_k, warp_idx_n});

    WarpFragmentC accum;
    accum.clear();

    WarpMma warp_mma;
    WarpFragmentA warp_frag_A[2];
    WarpFragmentB warp_frag_B[2];
    typename WarpMma::TransformedFragmentA transformed_frag_A[2];
    typename WarpMma::TransformedFragmentB transformed_frag_B[2];

    // Wait for the first stage, then prime the two-fragment rotation.
    cutlass::arch::NamedBarrier::sync(kWsThreads, kReadyBarrierBase + 0);
    warp_tile_iterator_A.set_kgroup_index(0);
    warp_tile_iterator_A.load(warp_frag_A[0]);
    ++warp_tile_iterator_A;
    warp_tile_iterator_B.set_kgroup_index(0);
    warp_tile_iterator_B.load(warp_frag_B[0]);
    ++warp_tile_iterator_B;
    warp_mma.transform(transformed_frag_A[0], transformed_frag_B[0],
                       warp_frag_A[0], warp_frag_B[0]);

    for (int k_iter = 0; k_iter < gemm_k_iterations; ++k_iter) {
      int const stage = k_iter % kWsStages;
      bool const last = (k_iter + 1 == gemm_k_iterations);

      CUTLASS_PRAGMA_UNROLL
      for (int warp_mma_k = 0; warp_mma_k < kWarpGemmIterations; ++warp_mma_k) {
        if (warp_mma_k == kWarpGemmIterations - 1) {
          // All fragments of this stage are in registers now: release the
          // producer for this buffer, then wait for the next stage.
          cutlass::arch::NamedBarrier::arrive(kWsThreads,
                                              kEmptyBarrierBase + stage);
          if (!last) {
            int const next_stage =
                (stage + 1 == kWsStages) ? 0 : (stage + 1);
            cutlass::arch::NamedBarrier::sync(kWsThreads,
                                              kReadyBarrierBase + next_stage);
            if (next_stage == 0) {
              warp_tile_iterator_A.add_tile_offset(
                  {0, -kWsStages * WsMmaBase::kWarpGemmIterations});
              warp_tile_iterator_B.add_tile_offset(
                  {-kWsStages * WsMmaBase::kWarpGemmIterations, 0});
            }
            warp_tile_iterator_A.set_kgroup_index(0);
            warp_tile_iterator_A.load(warp_frag_A[0]);
            ++warp_tile_iterator_A;
            warp_tile_iterator_B.set_kgroup_index(0);
            warp_tile_iterator_B.load(warp_frag_B[0]);
            ++warp_tile_iterator_B;
          }
        } else {
          warp_tile_iterator_A.set_kgroup_index(
              (warp_mma_k + 1) % kWarpGemmIterations);
          warp_tile_iterator_A.load(warp_frag_A[(warp_mma_k + 1) % 2]);
          ++warp_tile_iterator_A;
          warp_tile_iterator_B.set_kgroup_index(
              (warp_mma_k + 1) % kWarpGemmIterations);
          warp_tile_iterator_B.load(warp_frag_B[(warp_mma_k + 1) % 2]);
          ++warp_tile_iterator_B;
        }

        warp_mma.transform(
            transformed_frag_A[(warp_mma_k + 1) % 2],
            transformed_frag_B[(warp_mma_k + 1) % 2],
            warp_frag_A[(warp_mma_k + 1) % 2],
            warp_frag_B[(warp_mma_k + 1) % 2]);
        warp_mma(accum, transformed_frag_A[warp_mma_k % 2],
                 transformed_frag_B[warp_mma_k % 2], accum);
      }
    }

    __syncthreads();

    //
    // Epilogue: executed by the 128 consumer threads with virtual thread ids
    // 0..127 so the output mapping equals the stock 128-thread GEMM.
    //
    OutputOp output_op(params.output_op);
    cutlass::MatrixCoord threadblock_offset(
        threadblock_tile_offset.m() * ThreadblockShape::kM,
        threadblock_tile_offset.n() * ThreadblockShape::kN);

    typename Epilogue::OutputTileIterator iterator_C(
        params.params_C, params.ref_C.data(), params.problem_size.mn(),
        thread_idx, threadblock_offset, nullptr);
    typename Epilogue::OutputTileIterator iterator_D(
        params.params_D, params.ref_D.data(), params.problem_size.mn(),
        thread_idx, threadblock_offset, nullptr);

    Epilogue epilogue(shared.epilogue, thread_idx, warp_idx, lane_idx);
    epilogue(output_op, iterator_D, accum, iterator_C);
  } else {
    //
    // Producer role: global load + rb3 decode + shared-memory store. The 4
    // producer warps use virtual thread ids 0..127 for both the global and
    // the shared-memory iterators.
    //
    int const thread_idx = int(threadIdx.x) & (kWsConsumerThreads - 1);

    AIter iterator_A(params.params_A, params.ref_A.data(),
                     {params.problem_size.m(), problem_size_k}, thread_idx,
                     tb_offset_A, nullptr);
    IteratorB iterator_B(params.params_B, params.ref_B.data(),
                         {problem_size_k, params.problem_size.n()}, thread_idx,
                         tb_offset_B, nullptr);

    SmemIteratorA smem_iterator_A(shared.main_loop.operand_A_ref(), thread_idx);
    SmemIteratorB smem_iterator_B(shared.main_loop.operand_B_ref(), thread_idx);

    typename AIter::Fragment frag_A;
    typename IteratorB::Fragment frag_B;

    static_assert(SmemIteratorA::Fragment::kElements ==
                      AIter::Fragment::kElements,
                  "A fragment element count mismatch");
    static_assert(SmemIteratorB::Fragment::kElements ==
                      IteratorB::Fragment::kElements,
                  "B fragment element count mismatch");

    for (int k_iter = 0; k_iter < gemm_k_iterations; ++k_iter) {
      int const stage = k_iter % kWsStages;

      // With kWsStages buffers the first kWsStages stages are filled without
      // waiting; afterwards wait until the consumer has drained the buffer.
      if (k_iter >= kWsStages) {
        cutlass::arch::NamedBarrier::sync(kWsThreads,
                                          kEmptyBarrierBase + stage);
      }

      frag_A.clear();
      iterator_A.load(frag_A);
      ++iterator_A;
      frag_B.clear();
      iterator_B.load(frag_B);
      ++iterator_B;

      smem_iterator_A.store(frag_A);
      smem_iterator_B.store(frag_B);

      ++smem_iterator_A;
      ++smem_iterator_B;
      if (stage == kWsStages - 1) {
        smem_iterator_A.add_tile_offset({0, -kWsStages});
        smem_iterator_B.add_tile_offset({-kWsStages, 0});
      }

      cutlass::arch::NamedBarrier::arrive(kWsThreads,
                                          kReadyBarrierBase + stage);
    }

    __syncthreads();

    // The stock epilogue issues two block barriers per output iteration. The
    // producer warps never touch the epilogue, but must join those barriers so
    // the block does not diverge around __syncthreads().
    CUTLASS_PRAGMA_UNROLL
    for (int iter = 0; iter < Epilogue::OutputTileIterator::kIterations;
         ++iter) {
      __syncthreads();
      __syncthreads();
    }
  }
}

int const kWsSmemBytes = int(sizeof(WsSharedStorage));

template <typename AIter>
void launch_ws(typename AIter::TensorRef ref_A,
               typename IteratorB::TensorRef ref_B, torch::Tensor out,
               int64_t M, int64_t N, int64_t K) {
  using RefD = typename Epilogue::OutputTileIterator::TensorRef;
  using LayoutD = typename Epilogue::OutputTileIterator::Layout;

  cutlass::gemm::GemmCoord problem_size{int(M), int(N), int(K)};
  Swizzle swizzle;
  cutlass::gemm::GemmCoord grid_shape = swizzle.get_tiled_shape(
      problem_size,
      {ThreadblockShape::kM, ThreadblockShape::kN, ThreadblockShape::kK}, 1);

  RefD ref_D(reinterpret_cast<Bf16 *>(out.data_ptr()), LayoutD(int(N)));
  typename OutputOp::Params output_op(1.0f, 0.0f);

  WsParams<AIter> params;
  params.problem_size = problem_size;
  params.grid_tiled_shape = grid_shape;
  params.swizzle_log_tile = Swizzle().get_log_tile(grid_shape);
  params.params_A = typename AIter::Params(ref_A.layout());
  params.ref_A = ref_A;
  params.params_B = typename IteratorB::Params(ref_B.layout());
  params.ref_B = ref_B;
  params.params_C = typename Epilogue::OutputTileIterator::Params(
      ref_D.layout());
  params.ref_C = ref_D;
  params.params_D = params.params_C;
  params.ref_D = ref_D;
  params.output_op = output_op;

  int total_gemm_k_iterations =
      (problem_size.k() + ThreadblockShape::kK - 1) / ThreadblockShape::kK;
  int gemm_k_iterations =
      (total_gemm_k_iterations + grid_shape.k() - 1) / grid_shape.k();
  params.gemm_k_size = gemm_k_iterations * ThreadblockShape::kK;

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  static bool configured = false;
  if (!configured) {
    if (kWsSmemBytes >= (48 << 10)) {
      cudaError_t status = cudaFuncSetAttribute(
          ws_gemm_kernel<AIter>, cudaFuncAttributeMaxDynamicSharedMemorySize,
          kWsSmemBytes);
      TORCH_CHECK(status == cudaSuccess, "cudaFuncSetAttribute failed: ",
                  cudaGetErrorString(status));
    }
    configured = true;
  }

  dim3 grid = swizzle.get_grid_shape(params.grid_tiled_shape);
  ws_gemm_kernel<AIter><<<grid, kWsThreads, kWsSmemBytes, stream>>>(params);
  cudaError_t error = cudaGetLastError();
  TORCH_CHECK(error == cudaSuccess, "ws gemm launch failed: ",
              cudaGetErrorString(error));
}

void launch_gemm(torch::Tensor x, torch::Tensor header, torch::Tensor out) {
  int64_t const K = x.size(1);
  int64_t const M = out.size(0);
  int64_t const N = out.size(1);
  typename IteratorA::TensorRef ref_A(
      reinterpret_cast<Bf16 *>(header.data_ptr()),
      cutlass::layout::RowMajor(int(K)));
  typename IteratorB::TensorRef ref_B(
      reinterpret_cast<Bf16 *>(x.data_ptr()),
      cutlass::layout::ColumnMajor(int(K)));
  launch_ws<IteratorA>(ref_A, ref_B, out, M, N, K);
}

void launch_plain(torch::Tensor x, torch::Tensor weights, torch::Tensor out) {
  int64_t const K = x.size(1);
  int64_t const M = out.size(0);
  int64_t const N = out.size(1);
  typename IteratorAPlain::TensorRef ref_A(
      reinterpret_cast<Bf16 *>(weights.data_ptr()),
      cutlass::layout::RowMajor(int(K)));
  typename IteratorB::TensorRef ref_B(
      reinterpret_cast<Bf16 *>(x.data_ptr()),
      cutlass::layout::ColumnMajor(int(K)));
  launch_ws<IteratorAPlain>(ref_A, ref_B, out, M, N, K);
}

torch::Tensor fused_w1_gemm(torch::Tensor x, torch::Tensor header) {
  TORCH_CHECK(x.is_cuda() && header.is_cuda(), "inputs must be CUDA tensors");
  TORCH_CHECK(x.scalar_type() == torch::kBFloat16, "x must be bfloat16");
  TORCH_CHECK(header.scalar_type() == torch::kInt64, "header must be int64");
  TORCH_CHECK(header.numel() >= 6, "header too small");
  int64_t const M = x.size(0);
  int64_t const rows = header[4].item<int64_t>();
  auto out = torch::empty({rows, M}, x.options());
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
  int64_t const rows = weights.size(0);
  auto out = torch::empty({rows, M}, x.options());
  launch_plain(x, weights, out);
  return out;
}

void plain_w1_gemm_into(torch::Tensor x, torch::Tensor weights,
                        torch::Tensor out) {
  launch_plain(x, weights, out);
}

int64_t shared_storage_bytes() { return kWsSmemBytes; }
int64_t threads_per_block() { return kWsThreads; }
int64_t stages() { return kWsStages; }

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fused_w1_gemm", &fused_w1_gemm, "ws fused rb3 W1 GEMM");
  m.def("fused_w1_gemm_into", &fused_w1_gemm_into, "ws fused rb3 W1 GEMM into");
  m.def("plain_w1_gemm", &plain_w1_gemm, "ws plain bf16 W1 GEMM");
  m.def("plain_w1_gemm_into", &plain_w1_gemm_into,
        "ws plain bf16 W1 GEMM into");
  m.def("shared_storage_bytes", &shared_storage_bytes, "dynamic smem bytes");
  m.def("threads_per_block", &threads_per_block, "threads per block");
  m.def("stages", &stages, "pipeline stages");
}
