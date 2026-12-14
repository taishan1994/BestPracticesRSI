"""R24 supplemental checks against the untouched public reference, seed 2026."""
import importlib.util
from pathlib import Path
import sys
import torch

source = Path(sys.argv[1])
public = "/workspace/upstream/kernelbench/benchmarks/cuda/problems-rtxpro6000/02_deepseek_nsa"
sys.path.insert(0, public)
import reference

spec = importlib.util.spec_from_file_location("r24_small_reference", source)
candidate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(candidate)

for sequence, dim in ((2, 64), (3, 64), (63, 64), (64, 64), (129, 64), (2, 128), (3, 128), (63, 128), (64, 128), (129, 128)):
    reference.B, reference.H, reference.S, reference.D = 1, 1, sequence, dim
    init = reference.get_init_inputs()
    torch.manual_seed(2026)
    q, k, v = [tensor.cuda() for tensor in reference.get_inputs()]
    expected = reference.Model(*init).cuda().eval()(q, k, v)
    actual = candidate.Model(*init).cuda().eval()(q, k, v)
    delta = (actual.float() - expected.float()).abs()
    invalid = (delta > 0.1 + 0.1 * expected.float().abs()).sum().item()
    assert torch.isfinite(actual.float()).all().item(), (sequence, dim, "non-finite output")
    print(f"SMALL_SEED2026 S={sequence} D={dim} maxerr={delta.max().item():.9g} invalid={invalid}", flush=True)
    assert invalid == 0, (sequence, dim, delta.max().item(), invalid)
print("R24_SMALL_SEED2026_PASS", flush=True)
