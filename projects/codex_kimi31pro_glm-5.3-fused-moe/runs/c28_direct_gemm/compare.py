import statistics
from pathlib import Path
import torch
from torch.utils.cpp_extension import _import_module_from_library

module_dir = Path(__file__).resolve().parents[1]/'c18_cublas_grouped'/'build'
mod = _import_module_from_library('glm52_c18_cublas_grouped', str(module_dir), True)
for n in [1,16,32,64,128,256]:
    for output in [2048,4096]:
        torch.manual_seed(n*output)
        x=torch.randn(n,4096,device='cuda',dtype=torch.bfloat16)
        w=torch.randn(output,4096,device='cuda',dtype=torch.bfloat16)*.02
        expect=mod.gemm_blas_strided(x,w)
        group=mod.gemm_blas(x,w)
        diff=(expect.float()-group.float()).abs().max().item()
        assert diff < .08
        print('MATCH',n,output,diff,flush=True)
        for name,fn in [('DIRECT',mod.gemm_blas_strided),('GROUPED',mod.gemm_blas)]:
            for _ in range(10): fn(x,w)
            event_times=[]
            for _ in range(15):
                flush=torch.randn(128*1024*1024//4,device='cuda',dtype=torch.float32)
                a=torch.cuda.Event(enable_timing=True);b=torch.cuda.Event(enable_timing=True)
                a.record();fn(x,w);b.record();b.synchronize()
                event_times.append(a.elapsed_time(b))
            print('MATRIX',n,output,name,statistics.median(event_times),flush=True)
        del x,w,expect,group
        torch.cuda.empty_cache()
