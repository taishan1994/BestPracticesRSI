// Read-only CUDA resource probe for the current installed CUTLASS grouped type.
#include <cstdio>
#include <cuda_runtime.h>
#include <cutlass/numeric_types.h>
#include <cutlass/gemm/gemm.h>
#include <cutlass/gemm/device/gemm_grouped.h>
#include <cutlass/gemm/kernel/default_gemm_grouped.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/gemm/threadblock/threadblock_swizzle.h>

using Element = cutlass::bfloat16_t;
using Row = cutlass::layout::RowMajor;
using Column = cutlass::layout::ColumnMajor;
using Swizzle = cutlass::gemm::threadblock::GemmBatchedIdentityThreadblockSwizzle;
using Schedule = cutlass::gemm::kernel::GroupScheduleMode;

template<int K_VALUE>
struct SelectedKernel {
    using TB = cutlass::gemm::GemmShape<32, 256, K_VALUE>;
    using Warp = cutlass::gemm::GemmShape<16, 128, K_VALUE>;
    static constexpr int kBPE = cutlass::sizeof_bits<Element>::value;
    using Output = cutlass::epilogue::thread::LinearCombination<Element, 128 / kBPE, float, float>;
    using Kernel = typename cutlass::gemm::kernel::DefaultGemmGrouped<
        Element, Row, cutlass::ComplexTransform::kNone, 8,
        Element, Column, cutlass::ComplexTransform::kNone, 8,
        Element, Row, float, cutlass::arch::OpClassTensorOp,
        cutlass::arch::Sm80, TB, Warp, cutlass::gemm::GemmShape<16, 8, 16>,
        Output, Swizzle, 5, Schedule::kDeviceOnly>::GemmKernel;
};

template<int K_VALUE>
void probe(const char *label) {
    using K = typename SelectedKernel<K_VALUE>::Kernel;
    constexpr auto fn = cutlass::Kernel<K>;
    int device = -1, optin = -1, sm_per_block = -1, active = -1;
    auto device_status = cudaGetDevice(&device);
    auto optin_status = cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    auto sm_status = cudaDeviceGetAttribute(&sm_per_block, cudaDevAttrMaxSharedMemoryPerMultiprocessor, device);
    int bytes = static_cast<int>(sizeof(typename K::SharedStorage));
    auto attr_status = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    auto occ_status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, fn, K::kThreadCount, bytes);
    std::printf("PROBE K=%d kernel_threads=%d shared_bytes=%d device_optin=%d sm_shared=%d\n",
        K_VALUE, K::kThreadCount, bytes, optin, sm_per_block);
    std::printf("  getdevice=%s optin_query=%s sm_query=%s attr=%s occupancy=%s active=%d\n",
        cudaGetErrorName(device_status), cudaGetErrorName(optin_status), cudaGetErrorName(sm_status),
        cudaGetErrorName(attr_status), cudaGetErrorName(occ_status), active);
}
int main() {
    probe<32>("K32");
    probe<64>("K64");
    return 0;
}
