"""C47 BF16 matrix output against same-wrapper cuBLAS; no FP32 intermediates."""
from pathlib import Path
import torch
from torch.utils.cpp_extension import _import_module_from_library
p = Path(__file__).resolve().parent
m = _import_module_from_library('glm52_c47_k_outer', str(p / 'build'), True)
assert torch.cuda.current_device() == 0
for rows in [1, 16, 17, 31, 32, 33]:
    for N, K in [(128, 64), (128, 256), (129, 256), (256, 128)]:
        torch.manual_seed(rows + N + K)
        x = torch.randn(rows, K, device='cuda', dtype=torch.bfloat16)
        w = (torch.randn(N, K, device='cuda', dtype=torch.bfloat16) * .02).bfloat16()
        ref = m.gemm_blas(x, w)
        actual = m.k_outer_matrix(x, w)
        d = (actual.float() - ref.float()).abs()
        tol = .08 + .08 * ref.float().abs()
        bad = (d > tol).sum().item()
        print('UNIT', rows, N, K, 'max', d.max().item(), 'bad', bad, flush=True)
        if bad:
            print('ref', ref[:1, :12].float(), 'actual', actual[:1, :12].float(), flush=True)
        assert not bad, (rows, N, K)
print('ALL_UNIT_PASS', flush=True)
