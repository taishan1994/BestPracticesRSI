} // namespace decode_c40


// Keep one weight fragment/tile resident in shared for each K block while all
// true rows of this expert are processed. The original per-row tiling repeats
// weight loads by ceil(N/16); here K is the outer loop to eliminate that repeat.
__global__ __launch_bounds__(256)
void resident_moe(const BF16*const*xp,const BF16*const*w,float*const*out,const int*rows,int width,int reduction){
 int group=blockIdx.y,feature0=blockIdx.x*128+(threadIdx.x/32)*16,lane=threadIdx.x&31,warp=threadIdx.x/32;
 int mcount=rows[group]; if(mcount<=0)return;
 // Stage B as [K,feature] rather than [feature,K] to meet row_major fragment loader offsets.

 __shared__ BF16 activation[16][64],weights[64][128];__shared__ float result[8][16][16];
 const BF16*x=xp[group];
 wmma::fragment<wmma::accumulator,16,16,16,float>acc;
 wmma::fill_fragment(acc,0.f);
 for(int base=0;base<reduction;base+=64){
  __syncthreads(); // previous K-stage consumers must finish before overwriting this tile
  const BF16*wg=w[group]+blockIdx.x*128*reduction+base;
  for(int i=threadIdx.x;i<128*64;i+=256){int kk=i/128,feature=i%128;reinterpret_cast<uint16_t*>(weights)[i]=reinterpret_cast<const uint16_t*>(wg)[feature*reduction+kk];}
  __syncthreads();
  for(int row0=0;row0<mcount;row0+=16){
   int actual=min(16,mcount-row0);
   if(feature0<width) wmma::fill_fragment(acc,0.f);
   for(int i=threadIdx.x;i<1024;i+=256){int r=i/64,k=i%64;BF16 v=__float2bfloat16(0.f);if(r<actual&&base+k<reduction)v=x[(row0+r)*reduction+base+k];activation[r][k]=v;}
   __syncthreads();
   if(feature0<width){
   wmma::fill_fragment(acc,0.f);
   for(int kk=0;kk<64;kk+=16){
    
    __syncwarp();
    
    wmma::fragment<wmma::matrix_a,16,16,16,BF16,wmma::row_major>a;
    wmma::fragment<wmma::matrix_b,16,16,16,BF16,wmma::row_major>b;
    wmma::load_matrix_sync(a,&activation[0][kk],64);wmma::load_matrix_sync(b,&weights[kk][warp*16],128);wmma::mma_sync(acc,a,b,acc);
    wmma::store_matrix_sync(&result[warp][0][0],acc,16,wmma::mem_row_major);
    __syncwarp();
    for(int i=lane;i<actual*16;i+=32){int r=i/16,c=i%16;if(feature0+c<width)atomicAdd(out[group]+(row0+r)*width+feature0+c,result[warp][r][c]);}
   }
   __syncthreads();
   }
  }
 }
}
static bool resident_enabled=false;
void resident_dispatch(cudaStream_t stream,int groups,int width,int reduction,
 const std::vector<int>&rows,const std::vector<const void*>&a,const std::vector<const void*>&b,const std::vector<void*>&c){
 std::vector<int64_t>meta(3*groups);for(int g=0;g<groups;g++){meta[g]=(int64_t)a[g];meta[groups+g]=(int64_t)b[g];meta[2*groups+g]=(int64_t)c[g];}
 auto ptr=torch::empty({3*groups},torch::dtype(torch::kLong).device(torch::kCUDA));
 auto rr=torch::empty({groups},torch::dtype(torch::kInt).device(torch::kCUDA));
 cuda_ok(cudaMemcpyAsync(ptr.data_ptr(),meta.data(),meta.size()*8,cudaMemcpyHostToDevice,stream),"RF_pointer");
 cuda_ok(cudaMemcpyAsync(rr.data_ptr(),rows.data(),groups*4,cudaMemcpyHostToDevice,stream),"RF_rows");
 dim3 grid((width+127)/128,groups,1);
 resident_moe<<<grid,256,0,stream>>>(
  reinterpret_cast<const BF16*const*>(ptr.data_ptr<int64_t>()),
  reinterpret_cast<const BF16*const*>(ptr.data_ptr<int64_t>()+groups),
  reinterpret_cast<float*const*>(ptr.data_ptr<int64_t>()+2*groups),rr.data_ptr<int>(),width,reduction);
 cuda_ok(cudaPeekAtLastError(),"RF_launch");
}

