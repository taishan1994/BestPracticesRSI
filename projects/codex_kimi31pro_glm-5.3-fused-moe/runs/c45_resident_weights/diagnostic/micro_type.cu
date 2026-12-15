#include <cstdint>
#include <cuda_bf16.h>
using BF16=__nv_bfloat16;
__global__ void micro_assign(const BF16 *ww,int reduction) {
 int base=0;
 __shared__ BF16 a[16][64],weights[64][128];
 for(int i=threadIdx.x;i<128*64;i+=256){int k=i/128,feature=i%128;reinterpret_cast<uint16_t*>(weights)[i]=reinterpret_cast<const uint16_t*>(ww)[feature*reduction+base+k];}
}
