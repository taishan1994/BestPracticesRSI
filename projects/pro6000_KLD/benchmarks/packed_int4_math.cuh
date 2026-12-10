#pragma once
#include <cuda_bf16.h>

struct KldInt4Group {
#ifdef KLD_INT8_NATIVE
  unsigned packed[32];
#else
  unsigned low[16];
  unsigned high[16];
#endif
  float scale;
  int sum;
};
static_assert(sizeof(KldInt4Group) == 34 * sizeof(float));

// Each warp quantizes one 128-value group shared by all output tiles.
__device__ inline void kld_quantize_int4_groups(const __nv_bfloat16* input,
                                              KldInt4Group* groups, int count) {
  const int thread = blockIdx.x * blockDim.x + threadIdx.x;
  const int lane = threadIdx.x % 32;
#ifdef KLD_INT8_NATIVE
  constexpr int values_per_lane = 4, active_lanes = 32, limit = 127;
#else
  constexpr int values_per_lane = 8, active_lanes = 16, limit = 119;
#endif
  for (int g = thread/32; g < count; g += gridDim.x*blockDim.x/32) {
    float values[values_per_lane] = {};
    float peak = 0;
    if (lane < active_lanes) {
      #pragma unroll
      for (int i = 0; i < values_per_lane; ++i) {
        values[i] = __bfloat162float(input[g*128+lane*values_per_lane+i]);
        peak = fmaxf(peak,fabsf(values[i]));
      }
    }
    for (int d = 16; d > 0; d /= 2) peak = fmaxf(peak,__shfl_down_sync(0xffffffff,peak,d));
    peak = __shfl_sync(0xffffffff,peak,0);
    const float scale = peak / float(limit);
    const float inv_scale = peak > 0 ? float(limit) / peak : 0.0f;
    int sum = 0;
    if (lane < active_lanes) {
#ifdef KLD_INT8_NATIVE
      unsigned packed = 0;
      #pragma unroll
      for (int i = 0; i < values_per_lane; ++i) {
        const int q = __float2int_rn(values[i]*inv_scale);
        packed |= (unsigned(q)&255u) << (8*i);
        sum += q;
      }
      groups[g].packed[lane] = packed;
#else
      unsigned low = 0, high = 0;
      #pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int q = __float2int_rn(values[i]*inv_scale);
        const int upper = (q+8)>>4;
        high |= (unsigned(upper)&15u) << (4*i);
        low |= (unsigned(q-16*upper)&15u) << (4*i);
        sum += q;
      }
      groups[g].low[lane] = low;
      groups[g].high[lane] = high;
#endif
    }
    sum = __reduce_add_sync(0xffffffff,sum);
    if (lane == 0) {
      groups[g].scale = scale;
      groups[g].sum = sum;
    }
  }
}

#ifdef KLD_INT8_NATIVE
__device__ inline unsigned kld_unpack_signed_nibbles(unsigned packed) {
  const unsigned even = packed & 0x0f0fu, odd = (packed >> 4) & 0x0f0fu;
  const unsigned bytes = __byte_perm(even,odd,0x5140);
  return bytes | ((bytes & 0x08080808u) * 30u);
}

__device__ inline void kld_mma_int8(unsigned a0, unsigned a1, unsigned b0, unsigned b1,
                                   int& d0, int& d1, int& d2, int& d3) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
               "{%0,%1,%2,%3}, {%4,%4,%5,%5}, {%6,%7}, {%0,%1,%2,%3};"
               : "+r"(d0),"+r"(d1),"+r"(d2),"+r"(d3)
               : "r"(a0),"r"(a1),"r"(b0),"r"(b1));
}
#endif

// NVIDIA PTX m16n8k64 assigns A registers 0/2 to rows 0–7 and 1/3 to 8–15.
__device__ inline void kld_mma_int4(unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                   unsigned b0, unsigned b1,
                                   int& d0, int& d1, int& d2, int& d3) {
  asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+r"(d0),"+r"(d1),"+r"(d2),"+r"(d3)
               : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}

__device__ inline float2 kld_int4_project_group(const KldInt4Group& x,
                                              const unsigned* weights,
                                              const __nv_bfloat16* scale,
                                              const __nv_bfloat16* bias) {
  const int lane = threadIdx.x % 32;
  const int column = lane/4, pair = lane%4;
#ifdef KLD_INT8_NATIVE
  int dot0 = 0, dot1 = 0, dot2 = 0, dot3 = 0;
  #pragma unroll
  for (int chunk = 0; chunk < 4; ++chunk) {
    const int base = chunk*8 + pair;
    const auto* w = reinterpret_cast<const unsigned short*>(
        weights+(chunk/2)*64+column*8+(chunk%2)*4)+pair;
    kld_mma_int8(x.packed[base],x.packed[base+4],
                 kld_unpack_signed_nibbles(w[0]),kld_unpack_signed_nibbles(w[4]),
                 dot0,dot1,dot2,dot3);
  }
#else
  int lo0 = 0, lo1 = 0, hi0 = 0, hi1 = 0;
#ifndef KLD_INT4_DUAL_ROWS
  int lo2 = 0, lo3 = 0, hi2 = 0, hi3 = 0;
#endif
  #pragma unroll
  for (int chunk = 0; chunk < 2; ++chunk) {
    const int base = chunk*8+pair;
    const unsigned* w = weights+chunk*64+column*8+pair;
    const unsigned b0 = w[0], b1 = w[4];
#ifdef KLD_INT4_DUAL_ROWS
    kld_mma_int4(x.low[base],x.high[base],x.low[base+4],x.high[base+4],
                 b0,b1,lo0,lo1,hi0,hi1);
#else
    kld_mma_int4(x.low[base],x.low[base],x.low[base+4],x.low[base+4],
                 b0,b1,lo0,lo1,lo2,lo3);
    kld_mma_int4(x.high[base],x.high[base],x.high[base+4],x.high[base+4],
                 b0,b1,hi0,hi1,hi2,hi3);
#endif
  }
  const int dot0 = 16*hi0+lo0, dot1 = 16*hi1+lo1;
#endif
  if (lane < 4) {
    const int col = 2*lane;
    const float correction = float(x.sum);
    const float a = fmaf(__bfloat162float(bias[col]),correction,float(dot0));
    const float b = fmaf(__bfloat162float(bias[col+1]),correction,float(dot1));
    return make_float2(a*x.scale*__bfloat162float(scale[col]),
                       b*x.scale*__bfloat162float(scale[col+1]));
  }
  return make_float2(0,0);
}
