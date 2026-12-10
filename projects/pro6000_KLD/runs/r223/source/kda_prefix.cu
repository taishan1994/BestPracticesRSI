#include "cooperative_kda.cu"
#include "cooperative_moe.cu"

namespace {
constexpr int kHidden = 2304;
constexpr int kThreads = 256;
constexpr int kLayers = 3;
struct Layer {
  const BF* input;
  const BF* attention_norm;
  const BF* moe_norm;
  kld_kda::KDAArgs attention;
  kld_moe::MoeArgs moe;
  BF* result;
};

struct PrefixArgs {
  Layer layers[kLayers];
};

template <bool Residual, int ProjectionSplits = 0>
__device__ void normalize(const BF* input, BF* residual, const BF* weight, BF* output,
                          const float* projection = nullptr) {
  if (blockIdx.x != 0) return;
  __shared__ float warp_sums[kThreads/32], rms;
  const int lane = threadIdx.x % 32;
  float sum = 0.0f;
  for (int i = threadIdx.x; i < kHidden; i += kThreads) {
    float x = __bfloat162float(input[i]);
    if constexpr (Residual) {
      const BF delta = ProjectionSplits ? projection_output(projection,i,ProjectionSplits) : residual[i];
      const BF merged = __float2bfloat16(x + __bfloat162float(delta));
      residual[i] = merged;
      x = __bfloat162float(merged);
    }
    sum = fmaf(x, x, sum);
  }
  for (int d = 16; d > 0; d /= 2) sum += __shfl_down_sync(0xffffffff, sum, d);
  if (lane == 0) warp_sums[threadIdx.x / 32] = sum;
  __syncthreads();
  if (threadIdx.x == 0) {
    float total = 0.0f;
    for (float v : warp_sums) total += v;
    rms = rsqrtf(total / kHidden + 1.0e-6f);
  }
  __syncthreads();
  for (int i = threadIdx.x; i < kHidden; i += kThreads) {
    const float x = __bfloat162float(Residual ? residual[i] : input[i]);
    output[i] = __float2bfloat16((x*rms)*__bfloat162float(weight[i]));
  }
}

template <bool CacheState = true>
__device__ void run_prefix(const PrefixArgs& a, unsigned long long* trace = nullptr) {
  const auto grid = cg::this_grid();
#ifndef KLD_MOE_RESIDUAL
  const int thread = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = blockDim.x * gridDim.x;
#endif
  for (int i = 0; i < kLayers; ++i) {
    const Layer& layer = a.layers[i];
    normalize<false>(layer.input, nullptr, layer.attention_norm,
                     const_cast<BF*>(layer.attention.input));
    grid.sync();
#ifdef KLD_FUSED_PROJECTION_NORM
    kld_kda::attention<false,CacheState>(layer.attention,trace,4*i);
#else
    kld_kda::attention<true,CacheState>(layer.attention,trace,4*i);
    grid.sync();
#endif
#ifdef KLD_PREFIX_CAN_PROFILE
    phase_stamp(trace,11+5*i);
#endif
#ifdef KLD_FUSED_PROJECTION_NORM
    normalize<true,kld_kda::kChannels/kKldSplitK>(
        layer.input,layer.attention.result,layer.moe_norm,const_cast<BF*>(layer.moe.input),
        layer.attention.partials);
#else
    normalize<true>(layer.input,layer.attention.result,layer.moe_norm,const_cast<BF*>(layer.moe.input));
#endif
    grid.sync();
#ifdef KLD_MOE_RESIDUAL
    auto moe = layer.moe;
    moe.output = layer.result;
    kld_moe::moe<false,true>(moe,trace,12+5*i,layer.attention.result,12+5*i);
#else
    kld_moe::moe<false>(layer.moe,trace,12+5*i,nullptr,12+5*i);
    grid.sync();
    for (int col = thread; col < kHidden; col += stride) {
      layer.result[col] = __float2bfloat16(__bfloat162float(layer.attention.result[col])
                                          + __bfloat162float(layer.moe.output[col]));
    }
#endif
    grid.sync();
#ifdef KLD_PREFIX_CAN_PROFILE
    phase_stamp(trace,i+1);
#endif
  }
}

__global__ void kda_prefix(PrefixArgs a) {
  run_prefix(a);
}
}  // namespace

extern "C" int launch_kda_prefix(void* arguments, int device, void* stream_handle) {
  int sms = 0, active = 0;
  cudaError_t err = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  if (err != cudaSuccess) return err;
  err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, kda_prefix, kThreads, 0);
  if (err != cudaSuccess) return err;
  const int blocks = sms * std::min(active, 2);
  if (blocks < kld_kda::kHeads) return cudaErrorInvalidConfiguration;
  void* params[] = {arguments};
  return cudaLaunchCooperativeKernel(reinterpret_cast<void*>(kda_prefix), blocks, kThreads,
                                     params, 0, reinterpret_cast<cudaStream_t>(stream_handle));
}
