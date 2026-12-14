"""Unranked attention-only timing on the candidate's exact private kernel.
Source inputs are legal BF16 random K/V; these are development probes only, not
reference solutions, performance scoring, frozen inputs or other-model traces.
"""
from pathlib import Path
import argparse, hashlib, json, statistics
import torch
from torch.utils.cpp_extension import load_inline

p = argparse.ArgumentParser()
p.add_argument('--candidate',required=True)
p.add_argument('--ctx',type=int,default=8192)
p.add_argument('--repeat',type=int,default=25)
p.add_argument('--output',required=True)
a=p.parse_args()
root=Path(a.candidate)
raw=(root/'naive_kernels.cu').read_text()
extra=r'''
float gqa_case_time(torch::Tensor q,torch::Tensor k,torch::Tensor v,
torch::Tensor part,torch::Tensor ms,torch::Tensor ls,torch::Tensor y,
int64_t ctx,int64_t cap,int64_t splits,int64_t repeats) {
 auto stream=c10::cuda::getCurrentCUDAStream().stream();
 auto call=[&]() {
  if(splits==1) gqa_pair_complete<<<8,256,gqa_shared_detail::shared_bytes,stream>>>(
   fptr(q),bfptr(k),bfptr(v),fptr(y),(int)ctx,(int)cap,(int)splits,gqa_shared_detail::shared_bytes);
  else {
   gqa_shared_attention<<<8*splits,256,gqa_shared_detail::shared_bytes,stream>>>(
    fptr(q),bfptr(k),bfptr(v),fptr(part),fptr(ms),fptr(ls),
    (int)ctx,(int)cap,(int)splits,gqa_shared_detail::shared_bytes);
   gqa_shared_merge<<<16,128,0,stream>>>(fptr(part),fptr(ms),fptr(ls),fptr(y),(int)ctx,(int)splits);
  }
 };
 call(); C10_CUDA_KERNEL_LAUNCH_CHECK();cudaStreamSynchronize(stream);
 cudaEvent_t start,end;cudaEventCreate(&start);cudaEventCreate(&end);
 cudaEventRecord(start,stream);for(int i=0;i<repeats;++i)call();cudaEventRecord(end,stream);
 cudaEventSynchronize(end);float elapsed_ms;cudaEventElapsedTime(&elapsed_ms,start,end);
 cudaEventDestroy(start);cudaEventDestroy(end);return elapsed_ms;
}
'''
marker='PYBIND11_MODULE(TORCH_EXTENSION_NAME,m)'
assert raw.count(marker)==1
raw=raw.replace(marker,extra+'\n'+marker)
raw=raw.replace('m.def("step",&step,','m.def("gqa_time",&gqa_case_time);m.def("step",&step,')
unique=hashlib.sha256(raw.encode()).hexdigest()[:12]
ext=load_inline(name='private_gqa_parallel_'+unique,cpp_sources='',cuda_sources=raw,extra_cuda_cflags=['-O3','-std=c++17','-arch=sm_120a','--expt-relaxed-constexpr'],verbose=True)
ctx=a.ctx
q=torch.randn((16,128),dtype=torch.float32,device='cuda')
k=torch.randn((8,ctx,128),dtype=torch.bfloat16,device='cuda')
v=torch.randn((8,ctx,128),dtype=torch.bfloat16,device='cuda')
part=torch.empty(128*16*128,device='cuda',dtype=torch.float32)
ms=torch.empty(128*16,device='cuda',dtype=torch.float32)
ls=torch.empty_like(ms);y=torch.empty(16*128,device='cuda',dtype=torch.float32)
results={'context':ctx,'source_sha256':hashlib.sha256((root/'naive_kernels.cu').read_bytes()).hexdigest(),'repetitions':a.repeat,'scope':'unranked GQA+merge CUDA-event, same tensor repeatedly read (not whole model or benchmark)','cases':[]}
splits=[1] if ctx<256 else [1,2,4,8,16,24,32]
if ctx>8192:splits += [48,64,96,128]
for split in splits:
    times=[]
    for trial in range(7):
        t=ext.gqa_time(q,k,v,part,ms,ls,y,ctx,ctx,split,a.repeat)
        times.append(t*1000/a.repeat)
        print('MEASURED',json.dumps({'ctx':ctx,'split':split,'trial':trial,'us':times[-1]}),flush=True)
    results['cases'].append({'split':split,'block_count':8*split,'samples_us':times,'median_us':statistics.median(times),'mode':'direct-normalized' if split==1 else 'multi-split+merge'})
Path(a.output).write_text(json.dumps(results,indent=2))
print('FINAL',json.dumps(results),flush=True)
