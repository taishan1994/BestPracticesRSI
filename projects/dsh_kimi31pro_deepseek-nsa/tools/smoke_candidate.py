"""Small real-reference audit. Non-scoring development input only."""
import argparse, importlib.util, sys
from pathlib import Path
import torch

parser=argparse.ArgumentParser();parser.add_argument("source",type=Path);arg=parser.parse_args()
path=arg.source
sys.path.insert(0,'/workspace/upstream/kernelbench/benchmarks/cuda/problems-rtxpro6000/02_deepseek_nsa')
import reference
spec=importlib.util.spec_from_file_location('daughter_candidate',path)
mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
for S,D in ((1,64),(65,64),(127,64),(129,128),(513,64)):
 reference.B, reference.H, reference.S, reference.D=1,1,S,D
 init=reference.get_init_inputs()
 torch.manual_seed(42)
 q,k,v=[t.cuda() for t in reference.get_inputs()]
 target=reference.Model(*init).cuda().eval()(q,k,v)
 got=mod.Model(*init).cuda().eval()(q,k,v)
 dif=(got.float()-target.float()).abs()
 assert torch.isfinite(got.float()).all().item(),(S,D,False)
 maxerr=dif.max().item();bad=(dif>.1+.1*target.float().abs()).sum().item()
 print('SMOKE',S,D,maxerr,bad,flush=True)
 assert bad==0,(S,D,maxerr,bad)
print('R4_SMOKE_PASS',flush=True)
