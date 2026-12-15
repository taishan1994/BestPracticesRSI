import os
import torch
from torch.utils.cpp_extension import _import_module_from_library
assert os.environ['CUDA_VISIBLE_DEVICES']=='GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b'
b=_import_module_from_library('glm52_c54_split_gate_up','build',True)
for rows in [(1,3),(3,1),(4,3),(3,4),(1,4),(4,1),(4,4),(16,17),(128,17),(128,64),(129,127)]:
 x=torch.randn(sum(rows),4096,device='cuda',dtype=torch.bfloat16)
 for n in [2048,4096]:
  torch.manual_seed(718+n)
  w=torch.randn(2,n,4096,device='cuda',dtype=torch.bfloat16)*.02
  ref=torch.cat([b.gemm_blas(x[:rows[0]],w[0]),b.gemm_blas(x[rows[0]:],w[1])])
  for step in [1,2,4,8,20,40,4096]:
   try: parts=[b.gemm_blas(x[i:i+step].contiguous().reshape(-1,4096),w[0]) for i in range(0,sum(rows),step)]
   except RuntimeError as e:print('STEPERR',e);raise
   one=torch.cat(parts)
   assert torch.equal(ref,one),(rows,n,step,'one expert independent')
  if n==4096:
   refall=b.probe_w1(x,w,*rows,False)
   assert torch.equal(ref,refall),(rows,n,'parent4096')
   print('BASE',rows,n,'match',flush=True)
   split=b.probe_w1(x,w,*rows,True)
   for offset,desc in [(0,'first1024'),(1024,'last1024'),(2048,'upfirst1024'),(3072,'uplast1024')]:
    d=(ref[:,offset:offset+1024].float()-split[:,offset:offset+1024].float()).abs()
    print('SPLIT',rows,n,desc,'max',float(d.max()),'nonmatch',int((d>0).sum()),flush=True)
  else:
   # Just one half, fully separate new inputs to isolate N dependency.
   out0=b.gemm_blas(x[:rows[0]],w[0]);out1=b.gemm_blas(x[rows[0]:],w[1])
   ref2=torch.cat([out0,out1]);print('HALF_SEPARATE',rows,'eq',torch.equal(ref,ref2),flush=True)
 print('TRUE_ROWS',rows,'max',float(ref.float().abs().max()),'actual first row first',float(ref[0,0]),'sample',ref[0,32:40].float().tolist(),flush=True)
