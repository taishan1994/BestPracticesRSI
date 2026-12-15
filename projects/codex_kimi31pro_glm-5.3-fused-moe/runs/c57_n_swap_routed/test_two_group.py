import os, statistics
from pathlib import Path
import torch
from torch.utils.cpp_extension import load
assert os.environ['CUDA_VISIBLE_DEVICES']=='GPU-2a744e7d-cbc20f56-fc891a26c067' if False else os.environ['CUDA_VISIBLE_DEVICES']=='GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b'
p=Path(__file__).resolve().parent;b=p/'build_nd';b.mkdir(exist_ok=True)
ours=load(name='glm52_c57_nt_small',sources=[str(p/'variant.cu')],build_directory=str(b),extra_cuda_cflags=['-O3','-std=c++17','-gencode','arch=compute_120,code=sm_120'],extra_ldflags=['-lcublas'],verbose=True)
parent=load(name='glm52_c50_shared_overlap',sources=[str(p.parent/'c50_shared_overlap/variant.cu')],build_directory=str(p.parent/'c50_shared_overlap/build'),
 extra_include_paths=[str(Path.home() / 'p6000/BestPracticesRSI/third_party/cutlass-4.3.5/include')],
 extra_cuda_cflags=['-O3','-std=c++17','--expt-relaxed-constexpr','-DUSE_CUBLAS_GROUPED','-gencode','arch=compute_120,code=sm_120'],extra_ldflags=['-lcublas'],verbose=True)
flush=torch.empty(32*1024*1024,dtype=torch.float32,device='cuda')
def duration(fn,transpose=False):
 for _ in range(4):fn()
 ts=[]
 for _ in range(9):
  flush.zero_();torch.cuda.synchronize();e=torch.cuda.Event(True);f=torch.cuda.Event(True);e.record();y=fn()
  if transpose: y=y.t().contiguous()
  f.record();f.synchronize();ts.append(e.elapsed_time(f))
  assert y.float().isfinite().all()
 return statistics.median(ts)
for rows in [(16,16),(4,4),(16,23),(31,32),(64,56),(256,17),(512,386)]:
 torch.manual_seed(640)
 x=torch.randn(sum(rows),4096,device='cuda',dtype=torch.bfloat16);w=torch.randn(2,4096,4096,device='cuda',dtype=torch.bfloat16)*.02
 ct=ours.transposed(x,w,list(rows));torch.cuda.synchronize();y=ct.t().contiguous()
 expected=torch.cat([parent.gemm_blas(x[:rows[0]],w[0]),parent.gemm_blas(x[rows[0]:],w[1])])
 d=(expected.float()-y.float()).abs();bad=(d>.08+.08*expected.float().abs()).sum()
 print('NUMERIC',rows,'max',float(d.max()),'bad',int(bad),'finite',bool(y.float().isfinite().all()),flush=True)
 if bad: continue
 td=duration(lambda:ours.transposed(x,w,list(rows)),True)
 t=t
 tbase=duration(lambda:parent.gemm_blas(x[:rows[0]],w[0]))+duration(lambda:parent.gemm_blas(x[rows[0]:],w[1]))
 print('TIME',rows,'N/T+transpose',td,'two_parent_sum_ms',tbase,flush=True)
