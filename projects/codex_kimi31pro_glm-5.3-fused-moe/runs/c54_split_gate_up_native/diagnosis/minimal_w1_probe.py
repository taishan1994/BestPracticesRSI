"""C54 diagnostic only; never a timing or an official MoE substitute."""
import os
from pathlib import Path

import torch
from torch.utils.cpp_extension import _import_module_from_library

assert os.getenv("CUDA_VISIBLE_DEVICES") == "GPU-2a744e7c-1aff-5d3f-4bce-cda377304f9b"
ext = _import_module_from_library(
    "glm52_c54_split_gate_up", str(Path(__file__).resolve().parents[1] / "build"), True
)
torch.manual_seed(919)
x = torch.randn(8, 4096, device="cuda", dtype=torch.bfloat16)
w = torch.randn(2, 4096, 4096, device="cuda", dtype=torch.bfloat16) * 0.02
torch.cuda.synchronize()
parent = ext.probe_w1(x, w, 4, 4, False)
candidate = ext.probe_w1(x, w, 4, 4, True)
torch.cuda.synchronize()
for name, offset in [("gate", 0), ("up", 2048)]:
    p = parent[:, offset:offset + 2048].float()
    y = candidate[:, offset:offset + 2048].float()
    err = (p - y).abs()
    print(name, "max_abs", float(err.max()), "finite", bool(y.isfinite().all()), flush=True)
    for offset_rows in [0, 4]:
        print(name, "rows", offset_rows, "submatrix_max",
              float(err[offset_rows:offset_rows + 4, :4096].max()), flush=True)
print("candidate_is_correct", bool(((parent.float() - candidate.float()).abs() <= 0.08 + 0.08 * parent.float().abs()).all()), flush=True)
print("timing_allowed", False, "official_peak_fraction", None, flush=True)
