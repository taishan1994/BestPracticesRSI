#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <vector>
#include <cmath>
int main(){
 constexpr int G=4,M=32,N=1,K=64;
 std::vector<__nv_bfloat16> a(G*M*K),b(G*K*N);
 std::vector<float> true_expect(G*M*N);
 for(int g=0;g<G;g++){
  for(int j=0;j<M;j++)for(int k=0;k<K;k++)a[g*M*K+j*K+k]=__float2bfloat16((g+1)*.01f);
  for(int n=0;n<N;n++)for(int k=0;k<K;k++)b[g*K*N+n*K+k]=__float2bfloat16((g+1)*.2f);
  for(int n=0;n<N;n++)for(int j=0;j<M;j++)true_expect[g*M*N+n*M+j]=__float2bfloat16((g+1)*(g+1)*.128f);
 }
 __nv_bfloat16*da,*db,*dy;
 cudaMalloc(&da,a.size()*2);cudaMalloc(&db,b.size()*2);cudaMalloc(&dy,G*M*N*2);
 cudaMemcpy(da,a.data(),a.size()*2,cudaMemcpyHostToDevice);cudaMemcpy(db,b.data(),b.size()*2,cudaMemcpyHostToDevice);
void**pa;cudaMalloc(&pa,G*3*sizeof(void*)+8);void**pb=pa+G;void**pc=pa+2*G;
 std::vector<void*>av(G),bv(G),cv(G);
 for(int g=0;g<G;g++){av[g]=da; bv[g]=db;cv[g]=dy+g*M*N;}
 {std::vector<int>ms{M},ks{K};float one=1,zero=0;auto status=cublasGemmGroupedBatchedEx(h,&at,&bt,ms.data(),ms.data(),ks.data(),&one,(const void*const*)pa,CUDA_R_16BF,&K,(const void*const*)pb,CUDA_R_16BF,&K,&zero,(void*const*)pc,CUDA_R_16BF,&M,1,&N,CUBLAS_COMPUTE_32F);printf("sameAB2groups status=%d\n",int(status));cudaMemcpy(a.data(),dy,M*N*G*2,cudaMemcpyDeviceToHost);for(int g=0;g<G;g++)printf("g%d %g\n",g,__bfloat162float(a[g*M*N]));}
 cudaMemcpy(pa,av.data(),G*8,cudaMemcpyHostToDevice);cudaMemcpy(pb,bv.data(),G*8,cudaMemcpyHostToDevice);cudaMemcpy(pc,cv.data(),G*8,cudaMemcpyHostToDevice);
 cublasHandle_t h;cublasCreate(&h);
 cublasOperation_t at=CUBLAS_OP_T,bt=CUBLAS_OP_N;
 for(int mode=0;mode<4;mode++){
  cudaMemset(dy,0,G*M*N*2);
  int groups=mode%2?G:1;std::vector<int>zs(groups,mode%2?1:G);
  std::vector<cublasOperation_t>aa(groups,at),bb(groups,bt);
  std::vector<int>mm(groups,M),nn(groups,N),kk(groups,K),lad(groups,K),lbd(groups,K),lcd(groups,M);
  std::vector<float>al(G,1),be(G,0);
  int sz=mode<2?G*8:8;
  void *dA=pa,*dB=pb,*dC=pc;
  void *hA=av.data(),*hB=bv.data(),*hC=cv.data();
  if(mode>=2){dA=hA;dB=hB;dC=hC;}
  auto st=cublasGemmGroupedBatchedEx(h,aa.data(),bb.data(),mm.data(),nn.data(),kk.data(),al.data(),(const void*const*)dA,CUDA_R_16BF,lad.data(),(const void*const*)dB,CUDA_R_16BF,lbd.data(),be.data(),(void*const*)dC,CUDA_R_16BF,lcd.data(),groups,zs.data(),CUBLAS_COMPUTE_32F);
  auto ce=cudaGetLastError();auto sync=cudaDeviceSynchronize();
  printf("mode=%d status=%d err=%d sync=%d\n",mode,int(st),int(ce),int(sync));
  std::vector<__nv_bfloat16> out(G*M*N);cudaMemcpy(out.data(),dy,G*M*N*2,cudaMemcpyDeviceToHost);
  if(mode==0){
   float diff=0,expect=0;
   for(int g=0;g<G;g++)for(int nn=0;nn<N;nn++)for(int j=0;j<M;j++){
    float ref=0;for(int k=0;k<K;k++)ref+=__bfloat162float(a[g*M*K+j*K+k])*__bfloat162float(b[g*K*N+nn*K+k]);
    diff=fmaxf(diff,fabsf(ref-__bfloat162float(out[g*M*N+nn*M+j])));if(g==0&&nn==0&&j==0)expect=ref;
   }
   printf("CPU_REFERENCE delta=%g expect=%g got=%g\n",diff,expect,__bfloat162float(out[0]));
   for(int q=0;q<G*M*N;q++) if(fabsf(__bfloat162float(out[q])-true_expect[q])>.002f)printf("UNEXPECTED %d got=%g expect=%g\n",q,__bfloat162float(out[q]),true_expect[q]);
  }
  cudaMemset(dy,0,G*M*N*2);
  auto direct=cublasGemmEx(h,at,bt,M,N,K,&al[0],da,CUDA_R_16BF,K,db,CUDA_R_16BF,K,&be[0],dy,CUDA_R_16BF,M,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT);
  cudaMemcpy(a.data(),dy,M*N*2,cudaMemcpyDeviceToHost);
  printf("DIRECT status=%d",int(direct));for(int q=0;q<M*N;q++)printf(" %g",__bfloat162float(a[q]));printf("\n");
  {
  }
  for(int g=0;g<G;g++)printf("g%d %g %g\n",g,__bfloat162float(out[g*M*N]),(float)(g+1)*(g+1)*12.8);
 }
}
