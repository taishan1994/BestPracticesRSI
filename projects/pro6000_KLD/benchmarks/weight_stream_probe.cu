#include <algorithm>
#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CUDA(call) do {                                                \
  cudaError_t status = (call);                                          \
  if (status != cudaSuccess) {                                         \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(status)); \
    std::exit(1);                                                      \
  }                                                                    \
} while (0)

namespace {
// Actual packed weights plus one BF16 scale and zero per 128 weights.
constexpr int kHidden = 2304, kChannels = 4096, kIntermediate = 1024, kExperts = 9;
constexpr int vectors(int input, int output) {
  return (input*output/2 + (input/128)*output*4)/sizeof(uint4);
}
constexpr int kDenseKDA = vectors(kHidden, 4*kChannels) + vectors(kChannels, kHidden);
constexpr int kDenseMLA = vectors(kHidden, 6720) + vectors(512, 8192) + vectors(kChannels, kHidden);
constexpr int kGateUp = vectors(kHidden, 2*kIntermediate*kExperts);
constexpr int kDown = vectors(kIntermediate, kHidden*kExperts);
constexpr int kVectors = 3*kDenseKDA + kDenseMLA + 4*(kGateUp+kDown);
constexpr int kThreads = 256, kSamples = 31, kBarriers = 48;
namespace cg = cooperative_groups;

__global__ void initialize(uint4* source, int count) {
  for (int i = blockIdx.x*blockDim.x+threadIdx.x; i < count; i += gridDim.x*blockDim.x)
    source[i] = make_uint4(i*1664525u, i^0xabcd1234u, i*17u, i*23u);
}

__device__ void read(const uint4* source, int first, int count, uint4& total) {
  const int thread = blockIdx.x*blockDim.x+threadIdx.x;
  const int step = gridDim.x*blockDim.x;
  for (int i = thread; i < count; i += step) {
    const uint4 value = source[first+i];
    total.x ^= value.x;
    total.y ^= value.y;
    total.z ^= value.z;
    total.w ^= value.w;
  }
}

__global__ void stream(const uint4* source, uint4* result, int scenario) {
  auto grid = cg::this_grid();
  uint4 total = {};
  if (scenario == 0) {
    read(source,0,kVectors,total);
  } else if (scenario == 1 || scenario == 2) {
    int cursor = 0;
    for (int layer = 0; layer < 4; ++layer) {
      const int pieces[] = {layer < 3 ? kDenseKDA : kDenseMLA, kGateUp, kDown};
      for (int count : pieces) {
        read(source,cursor,count,total);
        cursor += count;
        if (scenario == 2) grid.sync();
      }
    }
  } else {
    for (int n = 0; n < kBarriers; ++n) grid.sync();
  }
  const int thread = blockIdx.x*blockDim.x+threadIdx.x;
  result[thread] = total;
}
}

int main() {
  cudaDeviceProp prop{};
  CUDA(cudaGetDeviceProperties(&prop,0));
  int resident = 0;
  CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,stream,kThreads,0));
  const int blocks = prop.multiProcessorCount*std::min(2,resident);
  uint4* source = nullptr;
  uint4* result = nullptr;
  CUDA(cudaMalloc(&source, kVectors*sizeof(uint4)));
  CUDA(cudaMalloc(&result, blocks*kThreads*sizeof(uint4)));
  initialize<<<blocks,kThreads>>>(source,kVectors);
  CUDA(cudaGetLastError());
  CUDA(cudaDeviceSynchronize());
  cudaEvent_t begin, end;
  CUDA(cudaEventCreate(&begin));
  CUDA(cudaEventCreate(&end));
  std::printf("{\"device\": \"%s\", \"sm_count\": %d, \"blocks\": %d, "
              "\"logical_bytes\": %zu, \"result_bytes\": %zu, \"samples\": %d, \"cases\": [\n",
              prop.name,prop.multiProcessorCount,blocks,kVectors*sizeof(uint4),
              blocks*kThreads*sizeof(uint4),kSamples);
  const char* names[] = {"bulk","sections","sections_with_barriers","barriers_only"};
  std::vector<float> samples[4];
  for (int trial = -16; trial < kSamples; ++trial) {
    for (int turn = 0; turn < 4; ++turn) {
      int scenario = ((trial+16)+turn)%4;
      void* args[] = {&source,&result,&scenario};
      CUDA(cudaEventRecord(begin));
      CUDA(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(stream),blocks,kThreads,args));
      CUDA(cudaEventRecord(end));
      CUDA(cudaEventSynchronize(end));
      float ms = 0;
      CUDA(cudaEventElapsedTime(&ms,begin,end));
      if (trial >= 0) samples[scenario].push_back(ms);
    }
  }
  std::vector<uint4> output(blocks*kThreads);
  uint4 checksum = {};
  for (unsigned i = 0; i < kVectors; ++i) {
    checksum.x ^= i*1664525u;
    checksum.y ^= i^0xabcd1234u;
    checksum.z ^= i*17u;
    checksum.w ^= i*23u;
  }
  for (int scenario = 0; scenario < 3; ++scenario) {
    void* args[] = {&source,&result,&scenario};
    CUDA(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(stream),blocks,kThreads,args));
    CUDA(cudaMemcpy(output.data(),result,output.size()*sizeof(uint4),cudaMemcpyDeviceToHost));
    uint4 observed = {};
    for (const uint4 v : output) {
      observed.x ^= v.x;
      observed.y ^= v.y;
      observed.z ^= v.z;
      observed.w ^= v.w;
    }
    if (observed.x != checksum.x || observed.y != checksum.y ||
        observed.z != checksum.z || observed.w != checksum.w) return 2;
  }
  for (int i = 0; i < 4; ++i) {
    auto& values = samples[i];
    std::sort(values.begin(),values.end());
    const int barriers = (i == 2 ? 12 : (i == 3 ? kBarriers : 0));
    std::printf("  {\"case\": \"%s\", \"barriers\": %d, \"min_us\": %.3f, "
                "\"median_us\": %.3f, \"p90_us\": %.3f}%s\n",
                names[i],barriers,1000*values.front(),1000*values[kSamples/2],
                1000*values[27],i == 3 ? "" : ",");
  }
  std::printf("], \"checksum\": [%u,%u,%u,%u]}\n",checksum.x,checksum.y,checksum.z,checksum.w);
  CUDA(cudaFree(result));
  CUDA(cudaFree(source));
  CUDA(cudaEventDestroy(begin));
  CUDA(cudaEventDestroy(end));
}
