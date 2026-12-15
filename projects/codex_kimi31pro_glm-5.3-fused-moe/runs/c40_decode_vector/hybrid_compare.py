import sys,torch,statistics
from pathlib import Path
p=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(p/'benchmarks/problems-rtxpro6000/01_glm52_fused_moe'),str(p/'benchmarks')]
import reference,solution
sys.path.insert(0,str(Path(__file__).parent));import importlib.util
spec=importlib.util.spec_from_file_location('c40solution',Path(__file__).parent/'offline-solution.py')
c40=importlib.util.module_from_spec(spec);spec.loader.exec_module(c40)
for T in [1,512,1024,4096]:
 torch.manual_seed(2026);a=reference.Model(T,256,8,1,4096,2048).cuda().eval()
 o=solution.Model(T,256,8,1,4096,2048).cuda().eval();n=c40.Model(T,256,8,1,4096,2048).cuda().eval()
 o.load_state_dict(a.state_dict());n.load_state_dict(a.state_dict())
 args=[v.cuda() for v in reference.get_inputs()]
 y=o(*args);z=n(*args);d=(y.float()-z.float()).abs();tol=.08+.08*y.float().abs()
 print('COMPARE',T,float(d.max()),float(d.mean()),int((d>tol).sum()),flush=True)
 assert (d<=tol).all(), (T, float(d.max()))
 for _ in range(10):n(*args)
 for name,model in [('C18',o),('C40',n)]:
  ts=[]
  for i in range(15):
   f=torch.empty(128*1024*1024//4,dtype=torch.float32,device='cuda');f.zero_();torch.cuda.synchronize()
   s=torch.cuda.Event(True);e=torch.cuda.Event(True);s.record();model(*args);e.record();e.synchronize();ts.append(s.elapsed_time(e))
  print('NATIVE_WRAPPER',T,name,statistics.median(ts),flush=True)
 del a,o,n,args,y,z;torch.cuda.empty_cache()
