#pragma once
#include <cuda_bf16.h>

__device__ inline float kld_dot8_bf16(unsigned int packed, const __nv_bfloat16* input,
                                      float zero, float scale, float accum) {
  const auto bias = __float2bfloat162_rn(128.0f + zero);
  const auto factor = __float2bfloat162_rn(scale);
  const auto* input_pairs = reinterpret_cast<const __nv_bfloat162*>(input);
  #pragma unroll
  for (int j = 0; j < 4; ++j) {
    const unsigned int chunk = (packed >> (8*j)) & 255u;
    // At 128 the BF16 unit in the last place is 1.
    __nv_bfloat162_raw bits{static_cast<unsigned short>(0x4300u | (chunk & 15u)),
                            static_cast<unsigned short>(0x4300u | (chunk >> 4))};
    const auto w = __hmul2(__hsub2(__nv_bfloat162(bits),bias),factor);
    const float2 wf = __bfloat1622float2(w), xf = __bfloat1622float2(input_pairs[j]);
    accum = fmaf(wf.x,xf.x,accum);
    accum = fmaf(wf.y,xf.y,accum);
  }
  return accum;
}
