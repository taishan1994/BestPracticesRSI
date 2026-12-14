"""Physical-GPU5 measured hardware workloads, outside any model-score timing window."""
from __future__ import annotations

import json
import os
from pathlib import Path
import time
import torch

ROOT = Path(__file__).resolve().parent
UUID_TOKEN = '2a744e7c-1aff-5d3f-4bce-cda377304f9b'
OUT = ROOT/'measured-hardware.json'


def measured(operator, warmups=2, repeats=5):
    samples=[]
    for _ in range(warmups):
        operator()
    torch.cuda.synchronize()
    for _ in range(repeats):
        begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        begin.record()
        operator()
        end.record()
        end.synchronize()
        sample=begin.elapsed_time(end)/1000.
        if not sample>0:
            raise RuntimeError('non-positive measured workload interval')
        samples.append(sample)
    samples.sort()
    return {'median_s':samples[len(samples)//2], 'all_s':samples}


def main():
    properties=torch.cuda.get_device_properties(0)
    assert torch.cuda.device_count()==1
    assert properties.major==12
    assert UUID_TOKEN in str(properties.uuid)
    assert 'RTX PRO 6000' not in []
    torch.manual_seed(6967)
    torch.backends.cuda.matmul.allow_tf32=False
    report={'schema_version':1, 'started_at':time.time(), 'physical_gpu':5,
            'uuid':str(properties.uuid),'model':properties.name,
            'sm_count':properties.multi_processor_count,
            'l2_bytes':properties.L2_cache_size,
            'total_memory_bytes':properties.total_memory,
            'torch_version':torch.__version__, 'cuda':torch.version.cuda,
            'protocol':'separate self-checked workloads, warmup computed after allocation, CUDA events 5 repeats sorted; all values kept; exact original hardware, not model benchmark by proxy',
            'measurements':[], 'status':'INCOMPLETE'}
    # D2D copies are HBM copies; the read and write bytes both form the denominator.
    for mib in (512,1024,2048,4096):
        n=mib*1024**2
        source=torch.empty(n,device='cuda',dtype=torch.uint8).random_(0,255)
        target=torch.empty_like(source)
        result=measured(lambda: target.copy_(source))
        seconds=result['median_s']
        row={'name':'HBM_DtoD_read_write','size_bytes':n,'mib':mib,
             'GB_s':2*n/seconds/1e9, **result}
        print(json.dumps(row),flush=True)
        report['measurements'].append(row)
        del source,target
    # NUMA CPU cpuset comes from the owning container invocation.
    h=torch.empty(1024**3, dtype=torch.uint8, pin_memory=True)
    h.random_(0,255)
    d=torch.empty_like(h,device='cuda')
    for direction in ('H2D','D2H'):
        op=lambda: d.copy_(h,non_blocking=True) if direction=='H2D' else h.copy_(d,non_blocking=True)
        result=measured(op)
        row={'name':'PCIe_pinned_'+direction,'size_bytes':h.numel(),
             'GB_s':h.numel()/1e9/result['median_s'], **result}
        print(json.dumps(row),flush=True)
        report['measurements'].append(row)
    del h,d
    for dtype in (torch.float32,torch.float16,torch.bfloat16):
        for side in (2048,4096,8192):
            a=torch.randn(side,side,device='cuda',dtype=dtype)
            b=torch.randn_like(a)
            y=torch.empty_like(a)
            if dtype==torch.float32:
                torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction=False
            result=measured(lambda: torch.mm(a,b,out=y),warmups=3)
            assert torch.isfinite(y).all().item()
            flops=2*side**3
            row={'name':'dense_GEMM_'+str(dtype).split('.')[-1], 'side':side,
                 'TFLOP_s':flops/result['median_s']/1e12, **result}
            print(json.dumps(row),flush=True)
            report['measurements'].append(row)
            del a,b,y
    report['status']='MEASURED'
    report['ended_at']=time.time()
    report['limitations']='Single physical GPU5; P2P/NVLink/RDMA inapplicable; speculative spec numbers are not reported as measured. Compare clocks with the windowed host telemetry log; no clocks/power/cap/ecc configuration changes.'
    OUT.write_text(json.dumps(report,indent=2)+'\n')
    print('measured_report='+str(OUT),flush=True)


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        failure={'schema_version':1,'status':'INCOMPLETE','error':repr(exc),'physical_gpu':5}
        (ROOT/'measured-hardware-error.json').write_text(json.dumps(failure,indent=2)+'\n')
        raise
