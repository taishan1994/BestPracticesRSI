#include <cuda_runtime.h>
#include <cstdio>
int main(){
 int n=0;cudaGetDeviceCount(&n);
 for(int a: {cudaDevAttrMaxSharedMemoryPerBlock,cudaDevAttrMaxSharedMemoryPerMultiprocessor,cudaDevAttrMaxSharedMemoryPerBlockOptin,cudaDevAttrMultiProcessorCount}){
  int v=-1; auto e=cudaDeviceGetAttribute(&v,(cudaDeviceAttr)a,0);
  printf("attr=%d v=%d err=%s\n",a,v,cudaGetErrorString(e));
 }
}
