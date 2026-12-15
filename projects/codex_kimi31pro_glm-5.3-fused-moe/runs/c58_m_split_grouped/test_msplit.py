import os, statistics
from pathlib import Path
from torch.utils.cpp_extension import load, _import_module_from_library
import torch
assert os.environ['CUDA_VISIBLE_DEVICES']=='GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b'
p=Path(__file__).parent;b=p/'actual_build';b.mkdir(exist_ok=True)
m=load(name='glm52_c58_m_slice',sources=[str(p/'msplit_work.cu')],build_directory=str(b),extra_cuda_cflags=['-O3','-std=c++17','-gencode','arch=compute_120,code=sm_120'],extra_ldflags=['-lcublas'],verbose=True)
r=_import_module_from_library('glm52_c50_shared_overlap',str(p.parent/'c50_shared_overlap/build'),True)
torch.manual_seed(648)
flush=torch.zeros(32*1024*1024,dtype=torch.float32,device='cuda')
def bench(fn):
 for _ in range(5):fn()
 ts=[]
 for _ in range(11):
  flush.zero_();torch.cuda.synchronize();a=torch.cuda.Event(True);z=torch.cuda.Event(True);a.record();out=fn();z.record();z.synchronize();ts.append(a.elapsed_time(z))
 return statistics.median(ts)
for rows in [(32,32),(4,4),(16,24),(64,56),(128,256),(386,512)]:
 x=torch.randn(sum(rows),4096,device='cuda',dtype=torch.bfloat16);w=torch.randn(2,4096,4096,device='cuda',dtype=torch.bfloat16)*.02
 splits=[]
 for i,num in enumerate(rows):
  step=64 if num>=128 else 32
  splits.extend([min(step,num-j) for j in range(0,num,int(step))])
 parent=[None for _ in splits]
 off=0;rr=[];bb=[];cc=[]
 for i,num in enumerate(rows):
  nn=num; rr.append(nn);bb.append(w[i]);off+=nn
 offsets=[0]+list(torch.tensor(rows).cumsum(0)[:-1].tolist())
 expected=torch.cat([r.gemm_blas(x[s:s+n],ww) for ww,s,n in zip(bb,offsets,rr)])
 for cap in [32,64,128,256,512]:
  piece=m.split_m(x,w,rows,cap)
  d=(piece.float()-expected.float()).abs();bad=int((d>.08+.08*expected.float().abs()).sum())
  print('VERIFY',rows,'cap',cap,'max',float(d.max()),'bad',bad,flush=True)
  if bad:continue
  ts=bench(lambda:m.split_m(x,w,rows,cap))
  ref=bench(lambda:torch.cat([r.gemm_blas(x[:rows[0]],w[0]),r.gemm_blas(x[rows[0]:],w[1])]))
  print('TIME',rows,'cap',cap,'ms',ts,'native_two_sum_ms',ref,flush=True)
