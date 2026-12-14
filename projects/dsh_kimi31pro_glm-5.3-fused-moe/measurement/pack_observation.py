"""Debug an exactly comparable multi-block pack call with on-device observations.

This is an auxiliary module, not solution.py. The printouts detect wrong counts,
starts, owners or flat indices while exercising exactly the same tensor sizes as
T=1 in the frozen task. No timings or comparison against official grader.
"""
import importlib.util
from pathlib import Path
import torch
from torch.utils.cpp_extension import load_inline

spec = importlib.util.spec_from_file_location('candidate', '/kb/work/r3/solution.py')
sol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sol)
src = sol._CUDA
include = '<cstdio>\n'
src = src.replace('#include <torch/extension.h>', '#include <torch/extension.h>\n#include <cstdio>')
src = src.replace(
    '    long flat = order[offsets[e] + slot];',
    '''    long flat = order[offsets[e] + slot];
    if (h == 0 && row == 0) {
      printf("PACK block=%d e=%d slot=%d count=%d off=%ld flat=%ld start=%d K=%d B=%d L=%d H=%d\\n", block, e, slot, counts[e], offsets[e], flat, starts[block], K, B, L, H);
    }''')
build = Path('/tmp/glm52_pack_observation')
build.mkdir(exist_ok=True)
ext = load_inline(name='glm52_r3_debug_probe', cpp_sources=[''], cuda_sources=[src],
                  build_directory=str(build), extra_cuda_cflags=['-O3'])
for random_input in [False, True]:
    x = torch.randn((1, 4096), device='cuda', dtype=torch.bfloat16) if random_input else torch.ones((1, 4096), device='cuda', dtype=torch.bfloat16)
    order = torch.tensor([4, 0, 6, 1, 5, 7, 2, 3], device='cuda', dtype=torch.int64)
    offsets = torch.arange(8, device='cuda', dtype=torch.int64)
    owners = torch.arange(8, device='cuda', dtype=torch.int32)
    starts = torch.zeros(8, device='cuda', dtype=torch.int32)
    counts = torch.ones(8, device='cuda', dtype=torch.int32)
    packed = torch.full((8, 16, 4096), float('nan'), device='cuda', dtype=torch.bfloat16)
    print('starting pack random=', random_input, flush=True)
    ext.pack(x, order, offsets, owners, starts, counts, packed, 8)
    torch.cuda.synchronize()
    print('nonzero', [(packed[i, 0] != 0).sum().item() for i in range(8)], flush=True)
print('Debug pack completed')
