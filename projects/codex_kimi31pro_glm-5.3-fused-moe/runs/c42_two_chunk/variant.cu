#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <vector>
namespace { using BF16=__nv_bfloat16;
constexpr int H=4096,I=2048,E=256,EIGHT=8;
__global__ void gather(const BF16*x,const int*route,BF16*y,int64_t n){int64_t r=blockIdx.x;for(int t=threadIdx.x*8;t<H;t+=2048)*reinterpret_cast<uint4*>(y+r*H+t)=*reinterpret_cast<const uint4*>(x+(route[r]/EIGHT)*H+t);}
__global__ void silu(const BF16*x,BF16*y,int64_t n){int64_t i=(int64_t)blockIdx.x*256+threadIdx.x;if(i<n){auto r=i/I,c=i%I;float a=__bfloat162float(x[r*2*I+c]),b=__bfloat162float(x[r*2*I+I+c]);y[i]=__float2bfloat16(a/(1.f+expf(-a))*b);}}
__global__ void init(const BF16*x,float*y,int64_t n){int64_t i=(int64_t)blockIdx.x*256+threadIdx.x;if(i<n)y[i]=__bfloat162float(x[i]);}
__global__ void reduce(const BF16*y,const int*r,const BF16*w,float*o,int64_t n){int64_t i=(int64_t)blockIdx.x*256+threadIdx.x;if(i<n){int p=r[i/H];atomicAdd(o+p/EIGHT*H+i%H,__bfloat162float(y[i])*__bfloat162float(w[p]));}}
__global__ void cast(const float*x,BF16*y,int64_t n){int64_t i=(int64_t)blockIdx.x*256+threadIdx.x;if(i<n)y[i]=__float2bfloat16(x[i]);}
struct Workspace { int streams;std::vector<cudaStream_t> st;std::vector<cublasHandle_t>h;std::vector<cudaEvent_t> start,done;std::vector<int64_t> p[2];std::vector<int>m[2],n[2],k[2],ld[2],ldc[2],batch[2];std::vector<float>a[2],b[2];std::vector<cublasOperation_t>opa[2],opb[2];std::vector<torch::Tensor> ptr;
 explicit Workspace(int s):streams(s),st(s),h(s),start(s),done(s),ptr(s){
  for(auto &v:p)v.resize(3*E);for(auto &v:m)v.resize(E);for(auto &v:n)v.resize(E);for(auto &v:k)v.resize(E);for(auto &v:ld)v.resize(E);for(auto &v:ldc)v.resize(E);for(auto &v:batch)v.resize(E);for(auto &v:a)v.resize(E,1.f);for(auto &v:b)v.resize(E,0.f);for(auto &v:opa)v.resize(E,CUBLAS_OP_T);for(auto &v:opb)v.resize(E,CUBLAS_OP_N);
  for(int j=0;j<s;j++){cudaStreamCreateWithFlags(&st[j],cudaStreamNonBlocking);cudaEventCreateWithFlags(&start[j],cudaEventDisableTiming);cudaEventCreateWithFlags(&done[j],cudaEventDisableTiming);cublasCreate(&h[j]);cublasSetStream(h[j],st[j]);ptr[j]=torch::empty({3*E},torch::dtype(torch::kLong).device(torch::kCUDA));}
 }
 void one(int id,cudaStream_t main,const std::vector<int>&rows,int width,int red,const std::vector<const void*>&opA,const std::vector<const void*>&opB,const std::vector<void*>&d){
  if(id>=streams)throw std::runtime_error("chunk id");int sz=rows.size();if(!sz)return;
  for(int g=0;g<sz;g++){p[id][g]=(int64_t)opB[g];p[id][sz+g]=(int64_t)opA[g];p[id][2*sz+g]=(int64_t)d[g];m[id][g]=width;n[id][g]=rows[g];k[id][g]=red;ld[id][g]=red;ldc[id][g]=width;a[id][g]=1;b[id][g]=0;batch[id][g]=1;}
  cublasSetStream(h[id],st[id]);cudaStreamWaitEvent(st[id],start[0],0);
  cudaMemcpyAsync(ptr[id].data_ptr(),p[id].data(),3*sz*8,cudaMemcpyHostToDevice,st[id]);
  auto rc=cublasGemmGroupedBatchedEx(h[id],opa[id].data(),opb[id].data(),m[id].data(),n[id].data(),k[id].data(),a[id].data(),(const void*const*)ptr[id].data_ptr<int64_t>(),CUDA_R_16BF,ld[id].data(),(const void*const*)(ptr[id].data_ptr<int64_t>()+sz),CUDA_R_16BF,ld[id].data(),b[id].data(),(void*const*)(ptr[id].data_ptr<int64_t>()+2*sz),CUDA_R_16BF,ldc[id].data(),sz,batch[id].data(),CUBLAS_COMPUTE_32F);
  TORCH_CHECK(rc==CUBLAS_STATUS_SUCCESS,"grouped status ",int(rc));
  TORCH_CHECK(cudaPeekAtLastError()==cudaSuccess,"grouped");cudaEventRecord(done[id],st[id]);
 }
 void finish(cudaStream_t main){for(int j=0;j<streams;j++)cudaStreamWaitEvent(main,done[j],0);}
};
}
torch::Tensor forward(torch::Tensor x,torch::Tensor ordered,torch::Tensor counts,torch::Tensor weights,torch::Tensor w1,torch::Tensor w2,torch::Tensor w1s,torch::Tensor w2s,int64_t nsplit){
 int n=x.size(0),nr=ordered.numel();auto ms=at::cuda::getCurrentCUDAStream();static std::unique_ptr<Workspace>w;
 if(!w||w->streams!=nsplit)w=std::make_unique<Workspace>(nsplit);
 auto packed=torch::empty({nr,H},x.options()),gu=torch::empty({nr,2*I},x.options()),hidden=torch::empty({nr,I},x.options()),down=torch::empty({nr,H},x.options()),sgu=torch::empty({n,2*I},x.options()),shid=torch::empty({n,I},x.options()),sy=torch::empty({n,H},x.options());
 gather<<<nr,256,0,ms>>>((const BF16*)x.data_ptr(),ordered.data_ptr<int>(),(BF16*)packed.data_ptr(),nr);
 const int*c=counts.data_ptr<int>();std::vector<int>rows;std::vector<const void*>a,b;std::vector<void*>d;int64_t off=0;
 auto make=[&](const BF16*in,const BF16*ww,BF16*out,int width,int red){int64_t cur=0;for(int e=0;e<E;e++)if(c[e]){rows.push_back(c[e]);a.push_back((const void*)(in+cur*red));b.push_back((const void*)(ww+(int64_t)e*width*red));d.push_back((void*)(out+cur*width));cur+=c[e];}};
 auto divided=[&](const char*stage,BF16*out,int width,int red,const BF16*in,const BF16*ww){
  for(int j=0;j<nsplit;j++){rows.clear();a.clear();b.clear();d.clear();int64_t cur=0;int64_t l=0;
   // Split true experts into contiguous groups, each with its own row bounds.
   for(int e=0;e<E;e++){int cnt=c[e];if(cnt){int slice=cnt/(int)nsplit;if((e+(stage[0]=='u'?0:1))%nsplit==j){rows.push_back(cnt);a.push_back(in+cur*red);b.push_back(ww+(int64_t)e*width*red);d.push_back(out+cur*width);}}cur+=cnt;}
   w->one(j,ms,rows,width,red,a,b,d);
  }
 };
 (void)make;
 // Baseline path for this incremental two-party chunk candidate: use ordinary
 // grouped on each disjoint real experts subset, never duplicates.
 auto dispatch=[&](const BF16*in,const BF16*ww,BF16*out,int width,int red){cudaEventRecord(w->start[0],ms);
  for(int j=0;j<nsplit;j++){rows.clear();a.clear();b.clear();d.clear();int64_t cur=0;
   for(int e=0;e<E;e++){int cnt=c[e];if(cnt&&e%nsplit==j){rows.push_back(cnt);a.push_back(in+cur*red);b.push_back(ww+(int64_t)e*width*red);d.push_back(out+cur*width);}cur+=cnt;}
   w->one(j,ms,rows,width,red,a,b,d);
  }
 };
 dispatch((const BF16*)packed.data_ptr(),(const BF16*)w1.data_ptr(),(BF16*)gu.data_ptr(),2*I,H);
 w->finish(ms);
 silu<<<(nr*I+255)/256,256,0,ms>>>((const BF16*)gu.data_ptr(),(BF16*)hidden.data_ptr(),nr*I);
 dispatch((const BF16*)hidden.data_ptr(),(const BF16*)w2.data_ptr(),(BF16*)down.data_ptr(),H,I);
 w->finish(ms);
 // Shared expert is a single real dense problem, only once, independent of split.
 auto plan=(const BF16*)x.data_ptr();auto shptr=(const BF16*)w1s.data_ptr(); auto outptr=(BF16*)sgu.data_ptr();
 rows={n};a={plan};b={shptr};d={outptr};w->one(0,ms,rows,2*I,H,a,b,d);cudaStreamWaitEvent(ms,w->done[0],0);
 silu<<<(n*I+255)/256,256,0,ms>>>((const BF16*)sgu.data_ptr(),(BF16*)shid.data_ptr(),n*I);
 plan=(const BF16*)shid.data_ptr();shptr=(const BF16*)w2s.data_ptr();outptr=(BF16*)sy.data_ptr();rows={n};a={plan};b={shptr};d={outptr};w->one(0,ms,rows,H,I,a,b,d);cudaStreamWaitEvent(ms,w->done[0],0);
 auto acc=torch::empty({n,H},x.options().dtype(torch::kFloat));init<<<(n*H+255)/256,256,0,ms>>>((const BF16*)sy.data_ptr(),acc.data_ptr<float>(),n*H);reduce<<<(nr*H+255)/256,256,0,ms>>>((const BF16*)down.data_ptr(),ordered.data_ptr<int>(),(const BF16*)weights.data_ptr(),acc.data_ptr<float>(),nr*H);
 auto out=torch::empty({n,H},x.options());cast<<<(n*H+255)/256,256,0,ms>>>(acc.data_ptr<float>(),(BF16*)out.data_ptr(),n*H);return out;
}
torch::Tensor probe(torch::Tensor x,torch::Tensor weight){
 auto stream=at::cuda::getCurrentCUDAStream();static std::unique_ptr<Workspace>w;
 if(!w)w=std::make_unique<Workspace>(1);else{}
 auto y=torch::empty({x.size(0),weight.size(0)},x.options());
 std::vector<int>rows{int(x.size(0))};
 std::vector<const void*>a{x.data_ptr()};std::vector<const void*>b{weight.data_ptr()};
 std::vector<void*>y_p{y.data_ptr()};
 for(int init=0;init<2;init++){
 cudaEventRecord(w->start[0],stream);
 w->one(0,stream,rows,weight.size(0),x.size(1),a,b,y_p);
 }
 cudaStreamWaitEvent(stream,w->done[0],0);return y;
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("forward",&forward);m.def("probe",&probe);}
