"""R16-only remote commands, invoked through existing tools/remote.py.
Usage on remote host: python3 /kb/work/r16/r16_run.py <command>
No grader execution, timing, or other candidate access.
"""
import os
from pathlib import Path
import subprocess
import sys

CONTAINER = 'r16-prototype'
WORK = str(Path.home() / 'kb-glm52/work/r16')
CONTAINER_WORK = '/kb/work/r16'

def docker(*args, env=None, stdout=None):
    e = dict(os.environ)
    e['TORCH_CUDA_ARCH_LIST'] = '12.0'
    if env:
        e.update(env)
    return subprocess.run(['docker', 'exec', '-e', 'TORCH_CUDA_ARCH_LIST=12.0',
                           CONTAINER, *args], env=e, stdout=stdout, check=True)

if sys.argv[1] == 'env':
    docker('/usr/bin/python3', '-c',
           'import torch; print(torch.__version__); print(torch.use_deterministic_algorithms(False)); print("CUDA", torch.cuda.is_available()); print(torch.cuda.get_device_properties(0))')
elif sys.argv[1] == 'compile':
    # Compilation host-visible under an explicit R16 path. No execution.
    code = 'from torch.utils.cpp_extension import load; load(name="glm52_moe_r16", sources=["' + str(Path(CONTAINER_WORK) / "r16_fused.cu") + '"], extra_cuda_cflags=["-O3", "-std=c++17"], build_directory="' + str(Path(CONTAINER_WORK) / ".build_r16") + '"); print("R16 COMPILE PASS", flush=True)'
    (Path(WORK) / '.build_r16').mkdir(exist_ok=True)
    (Path(WORK) / '.build_r16_fallback').mkdir(exist_ok=True)
    docker('/usr/bin/python3', '-c', code)
elif sys.argv[1] == 'diff':
    env = {'R16_USE_WMMA': '1'}
    e = dict(os.environ)
    e.update(env)
    subprocess.run(['docker', 'exec', '-e', 'TORCH_CUDA_ARCH_LIST=12.0',
                    '-e', 'R16_USE_WMMA=1', CONTAINER,
                    '/usr/bin/python3', '/kb/work/cached_diff.py',
                    '/kb/work/reference_dev_9981.pt', '/kb/work/r16/solution.py', '129,512,1000'],
                   env=e, check=True)
else:
    raise ValueError('unknown R16 command')
