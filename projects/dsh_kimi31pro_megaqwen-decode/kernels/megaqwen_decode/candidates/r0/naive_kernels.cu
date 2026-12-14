// Independent implementation for the public MegaQwen Decode problem.
// Four static Qwen-geometry decode layers; no grid-wide barriers.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <vector>

namespace {
constexpr int H=1024, I=3072, NQ=16, D=128, W=8;
constexpr float EPS=1e-6f, AS=0.08838834764831845f;
using bf=__nv_bfloat16;
__device__ __forceinline__ float f(bf x) {return __bfloat162float(x);}
__device__ __forceinline__ float rsum(float x) {
#pragma unroll
  for(int o=16;o;o>>=1) x+=__shfl_xor_sync(0xffffffffu,x,o);
  return x;
}
__device__ __forceinline__ float dot(const bf *row,const float *x,int n,int lane) {
  float sum=0;
  for(int j=lane*8;j<n;j+=256) {
    uint4 u=__ldg(reinterpret_cast<const uint4*>(row+j));
    const bf *w=reinterpret_cast<const bf*>(&u);
    const float4 a=*reinterpret_cast<const float4*>(x+j);
    const float4 b=*reinterpret_cast<const float4*>(x+j+4);
    const float wa[8]={f(w[0]),f(w[1]),f(w[2]),f(w[3]),f(w[4]),f(w[5]),f(w[6]),f(w[7])};
    sum+=wa[0]*a.x+wa[1]*a.y+wa[2]*a.z+wa[3]*a.w+wa[4]*b.x+wa[5]*b.y+wa[6]*b.z+wa[7]*b.w;
  }
  return rsum(sum);
}
__global__ void mix_kernel(const bf *previous,const bf *noise,float *residual) {
  int j=blockIdx.x*blockDim.x+threadIdx.x;
  if(j<H) residual[j]=f(__float2bfloat16(.5f*f(previous[j])+.5f*f(noise[j])));
}
__global__ void unround_bf16_x(const bf *x,float *out) {
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i<H) out[i]=f(x[i]);
}
__global__ void norm_kernel(const float *x,const bf *w,float *norm) {
  __shared__ float red[W];
  float sum=0;
  for(int j=threadIdx.x;j<H;j+=blockDim.x){float z=x[j];sum+=z*z;}
  sum=rsum(sum);
  if((threadIdx.x&31)==0)red[threadIdx.x>>5]=sum;
  __syncthreads();
  if(threadIdx.x<32){
    float s=threadIdx.x<W?red[threadIdx.x]:0;s=rsum(s);
    if(threadIdx.x==0)red[0]=rsqrtf(s/float(H)+EPS);
  }
  __syncthreads();
  for(int j=threadIdx.x;j<H;j+=blockDim.x)norm[j]=x[j]*red[0]*f(w[j]);
}
__global__ void qkv_kernel(const float *x,const bf *q,const bf *k,const bf *v,float *qo,float *ko,float *vo) {
  int row=blockIdx.x*W+(threadIdx.x>>5),lane=threadIdx.x&31;
  if(row>=4096)return;
  const bf *w=row<2048?q+row*H:(row<3072?k+(row-2048)*H:v+(row-3072)*H);
  float s=dot(w,x,H,lane);
  if(lane==0){if(row<2048)qo[row]=s;else if(row<3072)ko[row-2048]=s;else vo[row-3072]=s;}
}
__global__ void qk_rope_cache_kernel(float *q,const float *k,const float *v,const bf *qw,const bf *kw,const float *co,const float *si,bf *kc,bf *vc,int position,int maxSeq) {
  int head=blockIdx.x*W+(threadIdx.x>>5),lane=threadIdx.x&31;
  if(head>=24)return;
  bool iq=head<NQ,lo=lane<16;
  int h=iq?head:head-NQ;
  const float *raw=iq?q+h*D:k+h*D;
  const bf *nw=iq?qw:kw;
  float a[4],sum=0;
#pragma unroll
  for(int j=0;j<4;++j){a[j]=raw[lane*4+j];sum+=a[j]*a[j];}
  // Q/K RMSNorm must include all 128 dimensions (every lane), not just four.
  float scale=rsqrtf(rsum(sum)/float(D)+EPS);
#pragma unroll
  for(int j=0;j<4;++j)a[j]*=scale*f(nw[lane*4+j]);
  bf *kp=kc+((long long)h*maxSeq+position)*D;
  bf *vp=vc+((long long)h*maxSeq+position)*D;
#pragma unroll
  for(int j=0;j<4;++j){
    int d=lane*4+j;float other=__shfl_sync(0xffffffffu,a[j],lo?lane+16:lane-16);
    float c=co[(long long)position*64+d%64],s=si[(long long)position*64+d%64];
    float y=lo?a[j]*c-other*s:other*s+a[j]*c;
    if(iq)q[h*D+d]=y;
    else{kp[d]=__float2bfloat16(y);vp[d]=__float2bfloat16(v[h*D+d]);}
  }
}
__global__ void attention_kernel(const float *q,const bf *kc,const bf *vc,float *out,int len,int maxSeq) {
  __shared__ float qs[D],mx[W],su[W],partials[W][D];
  int head=blockIdx.x,kv=head/2,wid=threadIdx.x>>5,lane=threadIdx.x&31;
  for(int d=threadIdx.x;d<D;d+=blockDim.x)qs[d]=q[head*D+d];
  __syncthreads();
  const bf *kh=kc+(long long)kv*maxSeq*D,*vh=vc+(long long)kv*maxSeq*D;
  float m=-INFINITY,l=0,acc[4]={0,0,0,0},qq[4];
#pragma unroll
  for(int j=0;j<4;++j)qq[j]=qs[lane*4+j];
  for(int p=wid;p<len;p+=W){
    uint2 ku=__ldg(reinterpret_cast<const uint2*>(kh+(long long)p*D+lane*4));
    uint2 vu=__ldg(reinterpret_cast<const uint2*>(vh+(long long)p*D+lane*4));
    const bf *kb=reinterpret_cast<const bf*>(&ku),*vb=reinterpret_cast<const bf*>(&vu);
    float score=0;
#pragma unroll
    for(int j=0;j<4;++j)score+=qq[j]*f(kb[j]);
    score=rsum(score)*AS;
    float nm=fmaxf(m,score),em=expf(m-nm),ew=expf(score-nm);l=l*em+ew;
#pragma unroll
    for(int j=0;j<4;++j)acc[j]=acc[j]*em+ew*f(vb[j]);
    m=nm;
  }
  if(lane==0){mx[wid]=m;su[wid]=l;}
#pragma unroll
  for(int j=0;j<4;++j)partials[wid][lane*4+j]=acc[j];
  __syncthreads();
  if(wid==0){
    float gm=-INFINITY,total=0,o[4]={0,0,0,0};
#pragma unroll
    for(int w=0;w<W;++w)gm=fmaxf(gm,mx[w]);
    for(int w=0;w<W;++w)if(mx[w]>-INFINITY){float sc=expf(mx[w]-gm);total+=su[w]*sc;
#pragma unroll
      for(int j=0;j<4;++j)o[j]+=partials[w][lane*4+j]*sc;
    }
#pragma unroll
    for(int j=0;j<4;++j)out[head*D+lane*4+j]=o[j]/total;
  }
}
__global__ void o_kernel(const float *x,const bf *w,const float *res,float *out) {
  int row=blockIdx.x*W+(threadIdx.x>>5),lane=threadIdx.x&31;
  if(row<H){float s=dot(w+row*NQ*D,x,NQ*D,lane);if(lane==0)out[row]=res[row]+s;}
}
__global__ void gateup_kernel(const float *x,const bf *g,const bf *u,float *out) {
  int row=blockIdx.x*W+(threadIdx.x>>5),lane=threadIdx.x&31;
  if(row<I){float gs=dot(g+row*H,x,H,lane),us=dot(u+row*H,x,H,lane);if(lane==0)out[row]=(gs/(1.f+expf(-gs)))*us;}
}
__global__ void down_kernel(const float *x,const bf *w,const float *res,bf *out) {
  int row=blockIdx.x*W+(threadIdx.x>>5),lane=threadIdx.x&31;
  if(row<H){float s=dot(w+row*I,x,I,lane);if(lane==0)out[row]=__float2bfloat16(res[row]+s);}
}
bf *bfptr(const torch::Tensor &t) {
  return reinterpret_cast<bf *>(t.data_ptr<c10::BFloat16>());
}
float *fptr(const torch::Tensor &t) { return t.data_ptr<float>(); }
void step(std::vector<torch::Tensor> w,std::vector<torch::Tensor> s,
          torch::Tensor previous,torch::Tensor noise,
          std::vector<torch::Tensor> k,std::vector<torch::Tensor> v,
          torch::Tensor co,torch::Tensor si,int64_t position,int64_t maxSeq) {
  TORCH_CHECK(w.size()==44 && s.size()==10 && k.size()==4 && v.size()==4,"descriptor size");
  TORCH_CHECK(position>=0 && position<maxSeq,"cache position out of range");
  const int sizes[10]={1024,1024,1024,1024,2048,1024,1024,2048,1024,3072};
  for(int i=0;i<10;++i){
    TORCH_CHECK(s[i].is_cuda() && s[i].is_contiguous() && s[i].numel()==sizes[i],"scratch ",i," shape/layout");
    TORCH_CHECK(s[i].scalar_type()==((i==1||i==2)?torch::kBFloat16:torch::kFloat32),"scratch ",i," dtype");
  }
  for(auto const &t:w)TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type()==torch::kBFloat16,"weights");
  TORCH_CHECK(previous.is_cuda() && previous.is_contiguous() && previous.scalar_type()==torch::kBFloat16 && previous.numel()==H,"hidden");
  TORCH_CHECK(noise.is_cuda() && noise.is_contiguous() && noise.scalar_type()==torch::kBFloat16 && noise.numel()==H,"noise");
  for(auto const &t:{co,si})TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type()==torch::kFloat32,"rope table");
  for(auto const &t:{k[0],v[0]})TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type()==torch::kBFloat16,"cache");
  auto stream=c10::cuda::getCurrentCUDAStream().stream();
  mix_kernel<<<H,H,0,stream>>>(bfptr(previous),bfptr(noise),fptr(s[0]));
  bf *outputs[4]={bfptr(s[1]),bfptr(s[2]),bfptr(s[1]),bfptr(previous)};
  for(int l=0;l<4;++l) {
    bf *input = (l==0)?bfptr(previous):outputs[l-1];
    bf *output = outputs[l];
    // Every layer rounds back to BF16 exactly once at its output.
    if (l>0) unround_bf16_x<<<4,256,0,stream>>>(input,fptr(s[0]));



    norm_kernel<<<1,256,0,stream>>>(fptr(s[0]),bfptr(w[l*11]),fptr(s[3]));
    qkv_kernel<<<512,256,0,stream>>>(fptr(s[3]),bfptr(w[l*11+1]),bfptr(w[l*11+2]),bfptr(w[l*11+3]),fptr(s[4]),fptr(s[5]),fptr(s[6]));
    qk_rope_cache_kernel<<<3,256,0,stream>>>(fptr(s[4]),fptr(s[5]),fptr(s[6]),bfptr(w[l*11+4]),bfptr(w[l*11+5]),fptr(co),fptr(si),bfptr(k[l]),bfptr(v[l]),position,maxSeq);
    attention_kernel<<<16,256,0,stream>>>(fptr(s[4]),bfptr(k[l]),bfptr(v[l]),fptr(s[7]),position+1,maxSeq);
    o_kernel<<<128,256,0,stream>>>(fptr(s[7]),bfptr(w[l*11+6]),fptr(s[0]),fptr(s[8]));
    norm_kernel<<<1,256,0,stream>>>(fptr(s[8]),bfptr(w[l*11+7]),fptr(s[3]));
    gateup_kernel<<<384,256,0,stream>>>(fptr(s[3]),bfptr(w[l*11+8]),bfptr(w[l*11+9]),fptr(s[9]));
    down_kernel<<<128,256,0,stream>>>(fptr(s[9]),bfptr(w[l*11+10]),fptr(s[8]),output);
    // `input` is the prior layer BF16 state, not a final caller output scratch.
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  TORCH_CHECK(outputs[3]==bfptr(previous),"four even layers return caller output");
}
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("step",&step,"Four non-cooperative decode layers");}

