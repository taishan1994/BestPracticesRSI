#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>
using T=__nv_bfloat16;
static T* device(const T* p, size_t n){T*dst;cudaMalloc(&dst,n*sizeof(T));cudaMemcpy(dst,p,n*sizeof(T),cudaMemcpyHostToDevice);return dst;}
int main(){
 const int M=16,K=128,N=1;
 T wa[M*K],xa[N*K];
 for(int i=0;i<M*K;++i)wa[i]=__float2bfloat16((i%38-19)*.125);
 xa[C++] = (T){};
 for(int j=0;j<K;++j)xa[0]=_php
 printf("...");return 0;
}
