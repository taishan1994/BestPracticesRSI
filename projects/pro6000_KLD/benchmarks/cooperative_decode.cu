__device__ inline void phase_stamp(unsigned long long* trace, int index) {
#ifdef KLD_PROFILE_PHASES
  if (trace && blockIdx.x == 0 && threadIdx.x == 0) {
    unsigned long long value;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value));
    trace[index] = value;
  }
#endif
}

#define KLD_PREFIX_CAN_PROFILE
#include "kda_prefix.cu"
#include "cooperative_mla.cuh"

namespace {
struct DecodeArgs {
  PrefixArgs prefix;
  const BF* mla_input;
  const BF* attention_norm;
  const BF* moe_norm;
  kld_mla::Args attention;
  kld_moe::MoeArgs moe;
  BF* output;
  unsigned long long* trace;
};

template <bool PackedTiles>
__device__ __forceinline__ void decode_body(DecodeArgs a) {
  const auto grid = cg::this_grid();
  phase_stamp(a.trace,0);
#ifdef KLD_KDA_REGISTER_LONG_CONTEXT_ONLY
  run_prefix<PackedTiles>(a.prefix,a.trace);
#elif defined(KLD_KDA_REGISTER_SHORT_CONTEXT_ONLY)
  run_prefix<!PackedTiles>(a.prefix,a.trace);
#else
  run_prefix(a.prefix,a.trace);
#endif
  normalize<false>(a.mla_input,nullptr,a.attention_norm,const_cast<BF*>(a.attention.input));
  grid.sync();
#ifdef KLD_FUSED_PROJECTION_NORM
  kld_mla::attention<false,PackedTiles>(a.attention,a.trace);
#else
  kld_mla::attention<true,PackedTiles>(a.attention,a.trace);
  grid.sync();
#endif
  phase_stamp(a.trace,8);
#ifdef KLD_FUSED_PROJECTION_NORM
  normalize<true,kld_mla::kHeads*128/kKldSplitK>(
      a.mla_input,a.attention.result,a.moe_norm,const_cast<BF*>(a.moe.input),a.attention.partials);
#else
  normalize<true>(a.mla_input,a.attention.result,a.moe_norm,const_cast<BF*>(a.moe.input));
#endif
  grid.sync();
#ifdef KLD_MOE_RESIDUAL
  a.moe.output = a.output;
  kld_moe::moe<false,true>(a.moe,a.trace,26,a.attention.result,27);
  phase_stamp(a.trace,9);
#else
  kld_moe::moe<false>(a.moe,a.trace,26,nullptr,27);
  grid.sync();
  phase_stamp(a.trace,9);
  const int stride = gridDim.x * blockDim.x;
  for (int j = blockIdx.x*blockDim.x+threadIdx.x; j < kHidden; j += stride) {
    a.output[j] = __float2bfloat16(__bfloat162float(a.attention.result[j])
                                  + __bfloat162float(a.moe.output[j]));
  }
#endif
#ifdef KLD_PROFILE_PHASES
  grid.sync();
  phase_stamp(a.trace,10);
#endif
}

__global__
#ifdef KLD_TARGET_RESIDENCY
__launch_bounds__(kThreads,KLD_TARGET_RESIDENCY)
#endif
void kld_decode(DecodeArgs a) {
  decode_body<kld_mla::kPackedTiles>(a);
}

#ifdef KLD_MLA_SPECIALIZED_TILE_KERNELS
__global__
#ifdef KLD_PACKED_TARGET_RESIDENCY
__launch_bounds__(kThreads,KLD_PACKED_TARGET_RESIDENCY)
#endif
void kld_decode_packed(DecodeArgs a) {
  decode_body<true>(a);
}
#endif
}  // namespace

static const void* decode_kernel(int length) {
#ifdef KLD_MLA_SPECIALIZED_TILE_KERNELS
  if (length >= kld_mla::kPackedTileMinLength) return reinterpret_cast<const void*>(kld_decode_packed);
#endif
  return reinterpret_cast<const void*>(kld_decode);
}

static int decode_grid(int device, int blocks_per_sm, int length, int* blocks) {
  int sms = 0, active = 0;
  cudaError_t err = cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,device);
  if (err != cudaSuccess) return err;
  err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active,decode_kernel(length),kThreads,0);
  if (err != cudaSuccess) return err;
  if (blocks_per_sm < 1) return cudaErrorInvalidConfiguration;
  *blocks = sms * std::min(active,blocks_per_sm);
  return *blocks < kld_kda::kHeads ? cudaErrorInvalidConfiguration : cudaSuccess;
}

static int launch_grid(void* arguments, void* stream_handle, int blocks) {
  void* params[] = {arguments};
  const int length = static_cast<const DecodeArgs*>(arguments)->attention.length;
  return cudaLaunchCooperativeKernel(decode_kernel(length),blocks,kThreads,params,0,
                                     reinterpret_cast<cudaStream_t>(stream_handle));
}

extern "C" int launch_kld_decode_tuned(void* arguments, int device, void* stream_handle,
                                      int blocks_per_sm) {
  int blocks = 0;
  const int length = static_cast<const DecodeArgs*>(arguments)->attention.length;
  const int code = decode_grid(device,blocks_per_sm,length,&blocks);
  return code == cudaSuccess ? launch_grid(arguments,stream_handle,blocks) : code;
}

#ifdef KLD_PREPARED_DECODE_LAUNCH
extern "C" int kld_prepare_decode_grid(int device, int blocks_per_sm, int* blocks) {
  return decode_grid(device,blocks_per_sm,0,blocks);
}

extern "C" int launch_kld_decode_grid(void* arguments, void* stream_handle, int blocks) {
  return launch_grid(arguments,stream_handle,blocks);
}
#endif

#ifdef KLD_MLA_SPECIALIZED_TILE_KERNELS
extern "C" int kld_prepare_decode_grid_for_length(int device, int blocks_per_sm, int length, int* blocks) {
  return decode_grid(device,blocks_per_sm,length,blocks);
}
#endif

extern "C" int launch_kld_decode(void* arguments, int device, void* stream_handle) {
  return launch_kld_decode_tuned(arguments,device,stream_handle,2);
}

extern "C" int kld_mla_tile_tokens() { return kld_mla::kTile; }

#ifdef KLD_MLA_BF16_TILE_OUTPUT
extern "C" int kld_mla_tile_value_bytes() { return sizeof(BF); }
#endif
#ifdef KLD_MLA_ADAPTIVE_TILES
extern "C" int kld_mla_packed_tile_min_length() { return kld_mla::kPackedTileMinLength; }
#endif
