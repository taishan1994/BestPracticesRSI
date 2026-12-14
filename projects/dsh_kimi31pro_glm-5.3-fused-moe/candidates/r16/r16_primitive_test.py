"""Focused primitive tests with the authorized development reference weights.
The frozen R16 solution/CUDA source is not changed by this test.
"""
import sys
import torch
sys.path.insert(0, '/kb/work/r16/.build_r16')
import glm52_moe_r16 as ext
state = torch.load('/kb/work/reference_dev_9981.pt', map_location='cuda', weights_only=True)
w1, w2 = state['w1_routed'][0:1].contiguous(), state['w2_routed'][0:1].contiguous()
T, H, I = 17, 4096, 2048
torch.manual_seed(42)
x = torch.randn(T, H, dtype=torch.bfloat16, device='cuda')
for n in (1, 16, 17):
    M = (n + 15) // 16 * 16
    source = torch.arange(M, dtype=torch.int64, device='cuda').clamp_max(n - 1)
    valid = torch.arange(M, dtype=torch.int32, device='cuda') < n
    gu = torch.zeros(1, M, 2 * I, dtype=torch.bfloat16, device='cuda')
    hidden = torch.empty(1, M, I, dtype=torch.bfloat16, device='cuda')
    down = torch.empty(1, M, H, dtype=torch.bfloat16, device='cuda')
    ext.gate_up(x, w1, source, valid, gu, 1, 1)
    ext.swiglu(gu, hidden)
    ext.down(hidden, w2, down, 1)
    padded = x[source]
    gu_ref = (padded.float() @ w1[0].float().T).to(torch.bfloat16)
    hidden_ref = (torch.nn.functional.silu(gu_ref[:, :I].float()) * gu_ref[:, I:].float()).to(torch.bfloat16)
    down_ref = hidden_ref.float() @ w2[0].float().T
    gu_diff = (gu[0, :n].float() - gu_ref[:n].float()).abs()
    hidden_diff = (hidden[0, :n].float() - hidden_ref[:n].float()).abs()
    down_diff = (down[0, :n].float() - down_ref[:n]).abs()
    # Padding intentionally zeros the computation and never adds a copy of
    # the last valid route. Compare only actual routes numerically.
    assert gu[0, n:].count_nonzero().item() == 0, 'uninitialized gate/up padding'
    assert hidden[0, n:].count_nonzero().item() == 0, 'uninitialized SwiGLU padding'
    assert down[0, n:].count_nonzero().item() == 0, 'uninitialized down padding'
    assert gu_diff.max() < .1, f'gate/up max error {gu_diff.max()}'
    assert hidden_diff.max() < .1, f'SwiGLU max error {hidden_diff.max()}'
    assert down_diff.max() < .08, f'down max error {down_diff.max()}'
    accum = torch.zeros(T, H, device='cuda')
    weights = torch.rand(n, dtype=torch.bfloat16, device='cuda')
    ext.scatter(down, source, weights, valid, accum, 1)
    accum_ref = torch.zeros(T, H, device='cuda')
    accum_ref.index_add_(0, source[:n], down_ref[:n] * weights[:, None].float())
    scatter_diff = (accum - accum_ref).abs()
    assert scatter_diff.max() < .08, f'scatter max error {scatter_diff.max()}'
    print(f'ROUTES={n} PASS max gu={gu_diff.max().item():.8g} hidden={hidden_diff.max().item():.8g} '
          f'down={down_diff.max().item():.8g} scatter={scatter_diff.max().item():.8g}', flush=True)
es = [0, 1, 17, 131, 255]
w1a = state['w1_routed'][es].contiguous()
w2a = state['w2_routed'][es].contiguous()
source = (torch.arange(len(es), device='cuda').unsqueeze(1) * 16
          + torch.arange(16, device='cuda').unsqueeze(0)) % T
valid = torch.ones(len(es), 16, dtype=torch.bool, device='cuda')
gu = torch.zeros(len(es), 16, 2 * I, dtype=torch.bfloat16, device='cuda')
hidden = torch.empty(len(es), 16, I, dtype=torch.bfloat16, device='cuda')
down = torch.empty(len(es), 16, H, dtype=torch.bfloat16, device='cuda')
ext.gate_up(x, w1a, source, valid, gu, len(es), 1)
ext.swiglu(gu, hidden)
ext.down(hidden, w2a, down, len(es))
expected_gu = (x[source].float() @ w1a[0].transpose(1, 2).float()), 2, 3], device='cuda', dtype=torch.int64)
valid = torch.ones(len(es), dtype=torch.bool, device='cuda')
gu = torch.empty(len(es), 16, 2 * I, dtype=torch.bfloat16, device='cuda')
hidden = torch.empty(len(es), 16, I, dtype=torch.bfloat16, device='cuda')
down = torch.empty(len(es), 16, H, dtype=torch.bfloat16, device='cuda')
ext.gate_up(x, w1a, source, valid, gu, len(es), 1)
ext.swiglu(gu, hidden)
ext.down(hidden, w2a, down, len(es))
for a, e in enumerate(es):
    ref_gu = (x[a].float() @ state['w1_routed'][e].float().T).to(torch.bfloat16)
    ref_h = (torch.nn.functional.silu(ref_gu[:I].float()) * ref_gu[I:].float()).to(torch.bfloat16)
    ref_d = ref_h.float() @ state['w2_routed'][e].float().T
    actual = (gu[a, 0].float() - ref_gu.float()).abs().max().item()
    d = (down[a, 0].float() - ref_d).abs().max().item()
    assert actual < .1 and d < .08, f'expert {e}: actual={actual}, down={d}'
    print(f'EXPERT={e} PASS gu={actual:.8g} down={d:.8g}', flush=True)
torch.cuda.synchronize()
print('R16 PRIMITIVE TESTS PASS', flush=True)
