"""Locate multiexpert R16 gate/up discrepancies by owner and route row.

Diagnostic only; non-substitute for full `check.py`. All input structures use
same [A,16] layout as model. Compute per expert/per row error to expose
whether owner-index or batch matmul interpretation is incorrect.
"""
import sys
from pathlib import Path
import torch
sys.path.insert(0, '/kb/work/r16/.build_r16')
import glm52_moe_r16 as ext

state = torch.load('/kb/work/reference_dev_9981.pt', map_location='cuda', weights_only=True)
experts = [0, 1, 17, 131, 255]
A = len(experts)
H, I = 4096, 2048
w1 = state['w1_routed'][experts].contiguous()
w2 = state['w2_routed'][experts].contiguous()
T = 16
x = torch.randn(T, H, device='cuda', dtype=torch.bfloat16) * .05
source = torch.arange(A * 16, device='cuda', dtype=torch.int64).reshape(A, 16) % T
valid = torch.ones_like(source, dtype=torch.bool)
gu = torch.zeros(A, 16, 2 * I, device='cuda', dtype=torch.bfloat16)
hidden = torch.zeros(A, 16, I, device='cuda', dtype=torch.bfloat16)
down = torch.zeros(A, 16, H, device='cuda', dtype=torch.bfloat16)
ext.gate_up(x, w1, source, valid, gu, A, 1)
expected_gu = (x[source].float() @ w1.transpose(1, 2).float()).to(torch.bfloat16)
actual_gu = gu.float()
ext.swiglu(gu, hidden)
ext.down(hidden, w2, down, A)
expected_hidden = (torch.nn.functional.silu(expected_gu[..., :I].float()) * expected_gu[..., I:].float()).to(torch.bfloat16)
expected_down = expected_hidden.float() @ w2.transpose(1, 2).float()
torch.cuda.synchronize()
for owner, expert in enumerate(experts):
    print('expert', expert, 'owner', owner, flush=True)
    row_errors = []
    for r in range(16):
        e = (actual_gu[owner, r] - expected_gu[owner, r].float()).abs().max().item()
        row_errors.append(e)
    print('gate_row_max', row_errors, flush=True)
    print('hidden_max', (hidden[owner].float() - expected_hidden[owner].float()).abs().max().item(), flush=True)
    print('down_max', (down[owner].float() - expected_down[owner]).abs().max().item(), flush=True)
print('source', source.cpu(), flush=True)
