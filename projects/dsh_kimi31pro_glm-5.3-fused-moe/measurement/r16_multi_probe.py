"""Multi-expert primitive test with the kernel's required packed tile shape.

Only an arithmetic diagnostic, using real BF16 reference weights. This is
separate from and does not substitute for the frozen full-model check.
"""
from pathlib import Path
import sys
import torch
sys.path.insert(0, '/kb/work/r16/.build_r16')
import glm52_moe_r16 as ext

state = torch.load('/kb/work/reference_dev_9981.pt', map_location='cuda', weights_only=True)
experts = [0, 1, 17, 131, 255]
A = len(experts)
w1, w2 = state['w1_routed'][experts].contiguous(), state['w2_routed'][experts].contiguous()
T, H, I = 17, 4096, 2048
x = torch.randn(T, H, device='cuda', dtype=torch.bfloat16)
source = (torch.arange(A * 16, device='cuda') % T).reshape(A, 16).to(torch.int64)
valid = torch.ones_like(source, dtype=torch.bool)
# These inputs deliberately use the same contiguous [A,16] owner layout
# expected by the kernel, not the mistaken five-value flat source vector.
gu = torch.zeros(A, 16, 2 * I, dtype=torch.bfloat16, device='cuda')
hidden = torch.zeros(A, 16, I, dtype=torch.bfloat16, device='cuda')
down = torch.zeros(A, 16, H, dtype=torch.bfloat16, device='cuda')
with torch.no_grad():
    ext.gate_up(x, w1, source, valid, gu, A, 1)
    ext.swiglu(gu, hidden)
    ext.down(hidden, w2, down, A)
    expected_gu = (x[source].float() @ w1.transpose(1, 2).float()).to(torch.bfloat16)
    expected_h = (torch.nn.functional.silu(expected_gu[..., :I].float())
                  * expected_gu[..., I:].float()).to(torch.bfloat16)
    expected_down = expected_h.float() @ w2.transpose(1, 2).float()
gu_max = float((gu.float() - expected_gu.float()).abs().max())
h_max = float((hidden.float() - expected_h.float()).abs().max())
down_max = float((down.float() - expected_down).abs().max())
print(f'MULTI_GU={gu_max} HIDDEN={h_max} DOWN={down_max}', flush=True)
assert gu_max < 0.10 and h_max < 0.10 and down_max < 0.08
print('MULTI_EXPERT_PRIMITIVE_PASS', flush=True)
