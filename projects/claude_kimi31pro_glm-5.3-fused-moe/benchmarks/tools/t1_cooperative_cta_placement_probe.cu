// R057 auxiliary CTA placement observation; not a candidate GEMM or an official measurement.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cooperative_groups.h>
#include <cstdint>

namespace {
void cuda_check(cudaError_t status, const char* expression) {
  TORCH_CHECK(status == cudaSuccess, expression, ": ", cudaGetErrorString(status));
}
#define CUDA_CHECK(expression) cuda_check((expression), #expression)

__global__ void __launch_bounds__(256, 6) record_smid(uint32_t* smids) {
  if (threadIdx.x == 0) {
    uint32_t smid;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    smids[blockIdx.x] = smid;
  }
  cooperative_groups::this_grid().sync();
}

void launch_smid(const torch::Tensor& smids, int64_t blocks) {
  TORCH_CHECK(smids.is_cuda() && smids.is_contiguous()
              && smids.scalar_type() == at::kInt && smids.numel() == blocks,
              "One int32 output per CTA required");
  TORCH_CHECK(blocks == 576 || blocks == 1128, "Only the two preregistered grid sizes");
  const c10::cuda::CUDAGuard guard(smids.device());
  uint32_t* output = reinterpret_cast<uint32_t*>(smids.data_ptr<int32_t>());
  void* arguments[] = {&output};
  int device = 0;
  CUDA_CHECK(cudaGetDevice(&device));
  TORCH_CHECK(device == 0, "UUID masking must leave the fixed device as logical zero");
  auto stream = at::cuda::getCurrentCUDAStream();
  CUDA_CHECK(cudaLaunchCooperativeKernel(reinterpret_cast<const void*>(record_smid),
      dim3(static_cast<unsigned>(blocks)), dim3(256), arguments, 0, stream.stream()));
  CUDA_CHECK(cudaGetLastError());
}

std::vector<int64_t> placement_resources() {
  const c10::cuda::CUDAGuard guard(0);
  cudaFuncAttributes attributes{};
  CUDA_CHECK(cudaFuncGetAttributes(&attributes, reinterpret_cast<const void*>(&record_smid)));
  int blocks_per_sm = 0, cooperative = 0, device = 0;
  CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
      &blocks_per_sm, reinterpret_cast<const void*>(&record_smid), 256, 0));
  CUDA_CHECK(cudaGetDevice(&device));
  CUDA_CHECK(cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, device));
  cudaDeviceProp properties{};
  CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
  return {attributes.numRegs, blocks_per_sm, cooperative,
          static_cast<int64_t>(attributes.sharedSizeBytes), properties.multiProcessorCount};
}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("resources", &placement_resources);
  m.def("launch", &launch_smid);
}
