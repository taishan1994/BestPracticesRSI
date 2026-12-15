"""Heartbeat instrumentation only; executes the frozen official main unchanged.
This does not report or rewrite scores and is not a substitute benchmark.
"""
import os, sys, time, faulthandler
from pathlib import Path
faulthandler.register(__import__('signal').SIGUSR2, all_threads=True)
import re, yaml
P0 = Path(str(Path.home() / 'p6000/BestPracticesRSI/projects/codex_kimi31pro_GLM-5.3-Fused-MoE'))
_uuid = re.search(r'GPU-[a-f0-9-]+', yaml.safe_load((P0/'task.yaml').read_text())['hardware']['resource_limits']).group(0)
os.environ['CUDA_VISIBLE_DEVICES'] = _uuid
P = Path(str(Path.home() / 'p6000/BestPracticesRSI/projects/codex_kimi31pro_GLM-5.3-Fused-MoE'))
PROBLEM = P / 'benchmarks/problems-rtxpro6000/01_glm52_fused_moe'
sys.path[:0] = [str(P / 'benchmarks'), str(PROBLEM)]
import reference
import torch
print('ACTUAL_CUDA_UUID', torch.cuda.get_device_properties(torch.cuda.current_device()).uuid, flush=True)
class TracedReference(reference.Model):
 def __init__(self, *args):
  print('REFERENCE_INIT_BEGIN', args, flush=True)
  super().__init__(*args)
  print('REFERENCE_INIT_DONE', args, flush=True)
reference.Model = TracedReference
os.chdir(str(PROBLEM))
print('EXACT_OFFICIAL_BENCHMARK_SOURCE', (PROBLEM/'benchmark.py').read_bytes()[:35], flush=True)
exec(compile((PROBLEM/'benchmark.py').read_text(), str(PROBLEM/'benchmark.py'), 'exec'), {'__name__':'__main__','__file__':str(PROBLEM/'benchmark.py')})
