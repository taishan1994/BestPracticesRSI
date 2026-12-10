#pragma once

#include <cooperative_groups.h>

__device__ __forceinline__ void kld_grid_stamp(unsigned long long* trace, int index) {
#ifdef KLD_PROFILE_GRID_SPANS
  if (trace && threadIdx.x == 0) {
    unsigned long long time;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(time) :: "memory");
    trace[index*gridDim.x+blockIdx.x] = time;
  }
#endif
}

__device__ __forceinline__ void kld_grid_sync(cooperative_groups::grid_group grid,
                                             unsigned long long* trace, int mark) {
  kld_grid_stamp(trace,2*mark);
  grid.sync();
  kld_grid_stamp(trace,2*mark+1);
}
