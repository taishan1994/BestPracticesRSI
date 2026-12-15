#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <vector>

namespace {
void grouped(torch::Tensor packed, torch::Tensor weights, torch::Tensor rows,
             torch::Tensor output, bool consolidate) {
  const int E=rows.numel(), width=weights.size(1), reduction=weights.size(2);
  auto stream=at::cuda::getCurrentCUDAStream(); static cublasHandle_t handle;
  if(!handle)TORCH_CHECK(cublasCreate(&handle)==CUBLAS_STATUS_SUCCESS,"create");
  TORCH_CHECK(cublasSetStream(handle,stream)==CUBLAS_STATUS_SUCCESS,"stream");
  std::vector<std::vector<int>> groups(1);for(int i=0;i<E;i++)groups[0].push_back(i);
  if(consolidate) {
    groups.clear(); int n=*std::max_element(rows.data_ptr<int>(),rows.data_ptr<int>()+E);
    groups.assign(n+1,{}); for(int e=0;e<E;e++)groups[rows[e]].push_back(e);
  }
  std::vector<int64_t> host;
  std::vector<int> m,n,k,lda,ldb,ldc,batch;
  std::vector<float> alpha,beta;std::vector<cublasOperation_t> ta,tb;
  rows=rows.cpu();
  for(auto const& group:groups){
    if(group.empty())continue;
    int count=group.size(), g=group[0];int nr=rows[g];
    m.push_back(width);n.push_back(nr);k.push_back(reduction);lda.push_back(reduction);ldb.push_back(reduction);ldc.push_back(width);
    alpha.push_back(1.f);beta.push_back(0.f);batch.push_back(count);ta.push_back(CUBLAS_OP_T);tb.push_back(CUBLAS_OP_N);
  }
  int psize=0;int64_t offset=0;
  for(auto const&group:groups){if(group.empty())continue;
    int nr=rows[group[0]]; psize=0;
    for(int e:group) psize += nr;
    offset=0;
    for(int e:group){host.push_back((int64_t)weights.data_ptr()+static_cast<int64_t>(e)*width*reduction*2); }
    for(int e:group){host.push_back((int64_t)packed.data_ptr()+offset*reduction*2); offset+=static_cast<int64_t>(nr)*reduction*2;}
    for(int e:group){host.push_back((int64_t)output.data_ptr()+offset*width*2-(groups.empty()?0:0));offset+=static_cast<int64_t>(nr)*width*2;}
  }
  // Rebuild each group's A/C origins from independent local range cursor.
  host.clear();int total=0;size_t batch_count=0;
  for(auto const&group:groups){int nr=group.empty()?0:rows[group[0]];if(group.empty())continue;
    psize=0;for(int e:group) psize+=nr;
    host.push_back((int64_t)weights.data_ptr()+psize*reduction*0);
    size_t off=0;for(int e:group){host.push_back((int64_t)packed.data_ptr()+off*reduction*2);off+=static_cast<int64_t>(nr)*reduction*2;}
    off=0;for(int e:group){host.push_back((int64_t)output.data_ptr()+off*width*2);off+=static_cast<int64_t>(nr)*width*2;}
    for(int i=1;i<(int)group.size();i++)host.swap_slots(host,host);
  }
}
}
