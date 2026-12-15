"""Independent reduced GEMM gates for an N/K-tiled WMMA weight reader."""
import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import _import_module_from_library

assert os.environ["CUDA_VISIBLE_DEVICES"] == "GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b"
p = Path(__file__).resolve().parent
m = _import_module_from_library("glm52_c47_k_outer", str(p / "build"), True)
assert torch.cuda.current_device() == 0

for packed in [False, True]:
    for rows in [1, 3, 16, 17, 31, 32, 33]:
        for n, k in [(128, 64), (128, 256), (129, 64), (129, 256), (256, 128),
                     (257, 256), (512, 384), (129, 512)]:
            if packed and (n % 128 or k % 16):
                continue
            torch.manual_seed(rows + n + k)
            x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
            natural = (torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * .02).bfloat16()
            if n % 16:
                continue
            packed_w = natural.reshape(n // 16, 16, k // 16, 16).permute(0, 2, 3, 1).contiguous()
            unpacked = packed_w.reshape(n // 16, k // 16, 16, 16).permute(0, 3, 1, 2).reshape(n, k)
            if packed:
                assert torch.equal(unpacked, natural), "broken host packing roundtrip"
            w = packed_w.view(n, k)
            actual = m.matrix_packed(x, w) if packed else m.matrix_staged(x, natural)
            ref = m.gemm_blas(x, natural)
            delta = (actual.float() - ref.float()).abs()
            bad = int((delta > .08 + .08 * ref.float().abs()).sum())
            print("UNIT", "packed" if packed else "staged", rows, n, k,
                  "max", delta.max().item(), "bad", bad, flush=True)
            assert not bad, (packed, rows, n, k)
print("ALL_UNIT_PASS")
