#pragma once
#include <cuda_bf16.h>
#include <cstdint>

constexpr int kKldSplitK =
#ifdef KLD_SPLIT_K
    KLD_SPLIT_K;
#else
    256;
#endif

// PTX m16n8k16 repeats the single activation row on its 16 A rows. Read
// only row zero of D. The register mapping follows NVIDIA's PTX ISA.
__device__ inline unsigned int kld_weight_nibbles(const unsigned char* tile,
                                                    int column, int pair) {
#ifdef KLD_INTERLEAVE_MMA
  return reinterpret_cast<const uint16_t*>(tile)[column*4+pair];
#else
  const auto* bytes = tile+column*8+pair;
  return unsigned(bytes[0]) | (unsigned(bytes[4]) << 8);
#endif
}

__device__ inline unsigned int kld_dequant_pair(unsigned int byte, __nv_bfloat162 bias,
                                                __nv_bfloat162 scale) {
  const __nv_bfloat162_raw encoded{
    static_cast<unsigned short>(0x4300u | (byte & 15u)),
    static_cast<unsigned short>(0x4300u | (byte >> 4))};
  const __nv_bfloat162_raw weight = __hmul2(__hsub2(__nv_bfloat162(encoded),bias),scale);
  return unsigned(weight.x) | (unsigned(weight.y) << 16);
}

__device__ inline void kld_mma_bf16(unsigned a0, unsigned a1, unsigned b0, unsigned b1,
                                    float& d0, float& d1, float& d2, float& d3) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3}, {%4,%4,%5,%5}, {%6,%7}, {%0,%1,%2,%3};"
               : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3)
               : "r"(a0),"r"(a1),"r"(b0),"r"(b1));
}

#if defined(KLD_MMA_WEIGHTS_AS_A) || defined(KLD_MOE_WEIGHTS_AS_A)
struct KldWeightRows {
  __nv_bfloat162 scale0, bias0, scale1, bias1;
};

__device__ inline KldWeightRows kld_load_weight_rows(const __nv_bfloat16* scales,
                                                   const __nv_bfloat16* biases, int row) {
  return {{scales[row],scales[row]}, {biases[row],biases[row]},
          {scales[row+8],scales[row+8]}, {biases[row+8],biases[row+8]}};
}

#ifdef KLD_MMA_BYTE_PERMUTE
template <unsigned Byte>
__device__ __forceinline__ unsigned kld_dequant_permuted(unsigned packed, unsigned high,
                                                        __nv_bfloat162 bias, __nv_bfloat162 scale) {
  // Take the low nibble of the original byte and its four-bit shift.
  constexpr unsigned selector = ((4u + Byte) << 8) | Byte;
  unsigned encoded;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(encoded)
      : "r"(packed), "r"(high), "n"(selector));
  encoded = (encoded & 0x000f000fu) | 0x43004300u;
  const __nv_bfloat162_raw bits{static_cast<unsigned short>(encoded),
                              static_cast<unsigned short>(encoded >> 16)};
  const __nv_bfloat162_raw weight = __hmul2(__hsub2(__nv_bfloat162(bits),bias),scale);
  return unsigned(weight.x) | (unsigned(weight.y) << 16);
}
#endif

// Put 16 distinct output rows in A and repeat the single activation column in B.
__device__ inline void kld_mma_weight_row_bits(unsigned w0, unsigned w1,
                                             const unsigned* x, int pair,
                                             KldWeightRows affine,
                                             float& d0, float& d1, float& d2, float& d3) {
#ifdef KLD_MMA_BYTE_PERMUTE
  const unsigned packed = w0 | (w1 << 16);
  const unsigned high = packed >> 4;
  const unsigned a0 = kld_dequant_permuted<0>(packed,high,affine.bias0,affine.scale0);
  const unsigned a1 = kld_dequant_permuted<2>(packed,high,affine.bias1,affine.scale1);
  const unsigned a2 = kld_dequant_permuted<1>(packed,high,affine.bias0,affine.scale0);
  const unsigned a3 = kld_dequant_permuted<3>(packed,high,affine.bias1,affine.scale1);
#else
  const unsigned a0 = kld_dequant_pair(w0&255u,affine.bias0,affine.scale0);
  const unsigned a1 = kld_dequant_pair(w1&255u,affine.bias1,affine.scale1);
  const unsigned a2 = kld_dequant_pair(w0>>8,affine.bias0,affine.scale0);
  const unsigned a3 = kld_dequant_pair(w1>>8,affine.bias1,affine.scale1);
#endif
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d0),"+f"(d1),"+f"(d2),"+f"(d3)
               : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(x[pair]),"r"(x[pair+4]));
}

template <bool Dense>
__device__ inline void kld_mma_weight_rows(const unsigned char* packed,
                                         const unsigned* x, int row, int pair,
                                         KldWeightRows affine, unsigned long long shared_policy,
                                         float& d0, float& d1, float& d2, float& d3) {
#ifdef KLD_MMA_VECTOR_WEIGHT_ROWS
  const auto* address = reinterpret_cast<const unsigned*>(packed)+row*4+pair;
#ifdef KLD_MMA_WEIGHT_CACHE_GLOBAL
  unsigned both;
  asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(both) : "l"(address));
#elif defined(KLD_MMA_DENSE_L2_RETAIN)
  unsigned both;
  if constexpr (Dense) {
    unsigned long long policy;
#ifdef KLD_MMA_DENSE_L2_RETAIN_HALF
    asm("createpolicy.fractional.L2::evict_last.L2::evict_unchanged.b64 %0, 0.5;" : "=l"(policy));
#else
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
#endif
    asm("ld.global.L2::cache_hint.b32 %0, [%1], %2;" : "=r"(both) : "l"(address), "l"(policy));
  } else {
#ifdef KLD_MMA_EXPERT_L2_STREAM
#ifdef KLD_MMA_RETAIN_SHARED_EXPERT
    const auto policy = shared_policy;
#else
    unsigned long long policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
#endif
#ifdef KLD_MMA_EXPERT_BYPASS_L1
    asm("ld.global.cg.L2::cache_hint.b32 %0, [%1], %2;" : "=r"(both) : "l"(address), "l"(policy));
#else
    asm("ld.global.L2::cache_hint.b32 %0, [%1], %2;" : "=r"(both) : "l"(address), "l"(policy));
#endif
#else
    both = *address;
#endif
  }
#else
  const unsigned both = *address;
#endif
  const unsigned w0 = both & 65535u;
  const unsigned w1 = both >> 16;
#else
  const unsigned w0 = kld_weight_nibbles(packed,row,pair);
  const unsigned w1 = kld_weight_nibbles(packed,row+8,pair);
#endif
  kld_mma_weight_row_bits(w0,w1,x,pair,affine,d0,d1,d2,d3);
}

template <bool Dense = false>
__device__ inline float2 kld_project_weight_rows(const unsigned char* w,
                                               const __nv_bfloat16* scales,
                                               const __nv_bfloat16* biases,
                                               const unsigned* x, int k, int tile, int split,
                                               bool shared_expert = false) {
  const int lane = threadIdx.x%32, row = lane/4, pair = lane%4;
  float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
  unsigned long long shared_policy = 0;
#ifdef KLD_MMA_RETAIN_SHARED_EXPERT
  if constexpr (!Dense) {
    unsigned long long retained, streamed;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(retained));
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(streamed));
    shared_policy = shared_expert ? retained : streamed;
  }
#endif
  #pragma unroll
  for (int i = 0; i < kKldSplitK/128; ++i) {
    const int group = split*(kKldSplitK/128)+i;
    const int meta = (tile*(k/128)+group)*16;
    const auto affine = kld_load_weight_rows(scales+meta,biases+meta,row);
#ifdef KLD_MMA_PREFETCH_QUAD
    #pragma unroll
    for (int quad = 0; quad < 2; ++quad) {
      const int chunk = group*8+quad*4;
      const auto* words = reinterpret_cast<const uint4*>(w+(tile*(k/16)+chunk)*128);
      const uint4 packed = words[lane];
      const unsigned values[] = {packed.x,packed.y,packed.z,packed.w};
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const unsigned bits = values[j];
        kld_mma_weight_row_bits(bits&65535u,bits>>16,x+(chunk+j)*8,pair,
                                affine,d0,d1,d2,d3);
      }
    }
#else
    #pragma unroll
    for (int block = 0; block < 8; ++block) {
      const int chunk = group*8+block;
      kld_mma_weight_rows<Dense>(w+(tile*(k/16)+chunk)*128,x+chunk*8,
                                 row,pair,affine,shared_policy,d0,d1,d2,d3);
    }
#endif
  }
  return make_float2(d0,d2);
}
#endif
