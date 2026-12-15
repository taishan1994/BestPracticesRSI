from pathlib import Path
import torch
from torch.utils.cpp_extension import _import_module_from_library

mod = _import_module_from_library('glm52_c18_cublas_grouped', str(Path(__file__).parent/'build'), True)
print(torch.cuda.get_device_name(0), flush=True)
for rows in [1, 3, 32]:
    torch.manual_seed(rows)
    x = torch.randn(rows, 256, device='cuda', dtype=torch.bfloat16)
    w = torch.randn(384, 256, device='cuda', dtype=torch.bfloat16)
    expect = (x.float() @ w.float().t()).bfloat16()
    got = mod.gemm_blas(x, w)
    difference = (got.float()-expect.float()).abs()
    print('MATRIX', rows, 'finite', torch.isfinite(got).all().item(), 'max', difference.max().item(), 'mean_out', got.float().abs().mean().item(), 'mean_expected', expect.float().abs().mean().item(), flush=True)
    print('SAMPLE', got.float().flatten()[:12].tolist(), expect.float().flatten()[:12].tolist(), flush=True)
    got = mod.gemm_blas_strided(x, w)
    print('DIRECT GEMM', rows, 'finite', torch.isfinite(got).all().item(), 'max', (got.float()-expect.float()).abs().max().item(), flush=True)
    print('DIRECT SAMPLE', got.float().flatten()[:12].tolist(), flush=True)
for rows in [64, 128]:
    torch.manual_seed(rows)
    x = torch.randn(rows, 256, device='cuda', dtype=torch.bfloat16)
    w = torch.randn(384, 256, device='cuda', dtype=torch.bfloat16)
    expect = (x.float() @ w.float().t()).bfloat16()
    got=mod.gemm_blas(x,w)
    print('OTHER ROWS',rows,'finite',torch.isfinite(got).all().item(),'delta', (got.float()-expect.float()).abs().max().item(),flush=True)
print('PARAMS',mod.blas_params(torch.tensor([1.0],device='cuda'),torch.tensor([1.0],device='cuda')),flush=True)
