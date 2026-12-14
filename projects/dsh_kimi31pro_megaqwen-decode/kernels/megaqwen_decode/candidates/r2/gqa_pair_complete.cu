// Own verified implementation: two Q heads share each KV-group load.
// Complete online softmax in ONE CUDA kernel, no partial-global merge launch.
__global__ void gqa_pair_complete(const float *q, const bf *kc, const bf *vc,
                                  float *out, int len, int maxSeq) {
  __shared__ float qload[2][D], max_state[2][W], sum_state[2][W], weighted[2][W][D];
  const int kv = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  for (int d=threadIdx.x; d<D; d+=blockDim.x) {
    qload[0][d]=q[(2*kv)*D+d];
    qload[1][d]=q[(2*kv+1)*D+d];
  }
  __syncthreads();
  const bf *kh=kc+(long long)kv*maxSeq*D;
  const bf *vh=vc+(long long)kv*maxSeq*D;
  float m[2]={-INFINITY,-INFINITY}, l[2]={0.f,0.f};
  float acc[2][4]={{0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f}};
  float query[2][4];
#pragma unroll
  for(int h=0;h<2;++h)
#pragma unroll
    for(int j=0;j<4;++j)query[h][j]=qload[h][lane*4+j];
  for(int pos=warp;pos<len;pos+=W) {
    ulonglong_index_t unused=0; // temporary unused identifier
    const long long off=(long long)pos*D+lane*4;
    uint2 kr=__ldg(reinterpret_cast<const uint2*>(kh+off));
    uint2 vr=__ldg(reinterpret_cast<const uint2*>(vh+off));
    const bf *kb=reinterpret_cast<const bf*>(&kr);
    const bf *vb=reinterpret_cast<const bf*>(&vr);
    float kval[4],vval[4];
#pragma unroll
    for(int j=0;j<4;++j){kval[j]=f(kb[j]);vval[j]=f(vb[j]);}
#pragma unroll
    for(int h=0;h<2;++h) {
      float score=0.f;
#pragma unroll
      for(int j=0;j<4;++j)score+=query[h][j]*kval[j];
      score=rsum(score)*AS;
      float newest=fmaxf(m[h],score);
      float prior=expf(m[h]-newest),next=expf(score-newest);
      l[h]=l[h]*prior+next;
#pragma unroll
      for(int j=0;j<4;++j)acc[h][j]=acc[h][j]*prior+next*vval[j];
      m[h]=newest;
    }
  }
  if(lane==0)
#pragma unroll
    for(int h=0;h<2;++h){max_state[h][warp]=m[h];sum_state[h][warp]=l[h];}
#pragma unroll
  for(int h=0;h<2;++h)
#pragma unroll
    for(int j=0;j<4;++j)weighted[h][warp][lane*4+j]=acc[h][j];
  __syncthreads();
  if(warp<2) {
    const int head = 2*kv+warp;
    float global_max=-INFINITY,den=0.f,outacc[4]={0.f,0.f,0.f,0.f};
#pragma unroll
    for(int w=0;w<W;++w)global_max=fmaxf(global_max,max_state[warp][w]);
#pragma unroll
    for(int w=0;w<W;++w)if(max_state[warp][w]>-INFINITY){
      float rescale=expf(max_state[warp][w]-global_max);
      den+=sum_state[warp][w]*rescale;
#pragma unroll
      for(int j=0;j<4;++j)outacc[j]+=weighted[warp][w][lane*4+j]*rescale;
    }
#pragma unroll
    for(int j=0;j<4;++j)out[head*D+lane*4+j]=outacc[j]/den;
  }
}
