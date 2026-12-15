from pathlib import Path
import torch
from torch.utils.cpp_extension import _import_module_from_library

mod = _import_module_from_library('glm52_c16_tile_warp', str(Path(__file__).parent/'build'), True)
torch.manual_seed(1)
x = torch.randn(1, 4096, device='cuda', dtype=torch.bfloat16)
w1 = torch.randn(256, 4096, 4096, device='cuda', dtype=torch.bfloat16)*0.02
w2 = torch.randn(256, 4096, 2048, device='cuda', dtype=torch.bfloat16)*0.02
s1 = torch.randn(1, 4096, 4096, device='cuda', dtype=torch.bfloat16)*0.02
s2 = torch.randn(1, 4096, 2048, device='cuda', dtype=torch.bfloat16)*0.02
ids = torch.tensor([[1, 20, 65, 100, 2, 201, 27, 9]], dtype=torch.long, device='cuda')
routes = torch.argsort(ids.flatten(), stable=True).int()
lane_ids = ids.flatten().gather(0, routes.long())
counts = torch.bincount(lane_ids, minlength=256).int().cpu()
packed, gu, hidden, down, debug_output = mod.debug_stages(x, routes, counts, w1, w2, s1, s2)
print('OUT_SHAPE',debug_output.shape,'route_expect_shape',expect.shape if 'expect' in globals() else 'not-computed',flush=True)
expected = (packed.unsqueeze(1).float() @ w1[lane_ids].float().transpose(1,2)).squeeze(1).bfloat16()
delta = (gu[:8].float()-expected.float()).abs()
print('ROUTED_FINITE', torch.isfinite(gu[:8]).all().item(), 'MAX_DELTA', delta.max().item(), 'MEAN', delta.mean().item())
idx = delta.argmax()
pos = [int(v) for v in (delta == delta.max()).nonzero()[0]]
loc = tuple(pos)
print('WORST', pos, gu[loc].item(), expected[loc].item(), 'GT0', (delta > 0.02).nonzero().tolist()[:32], flush=True)
print('POINT',gu[loc].item(),expected[loc].item(),delta[loc].item(), flush=True)
print('DELTA_IMMEDIATE',gu[:8].float().sub(expected.float()).abs().max().item(),delta.max().item(),flush=True)
for i in range(8):
    d = delta[i]
    result = (gu[i].float()-expected[i].float()).abs()
    print('EXPERT', i, lane_ids[i].item(), gu[i].float().abs().mean().item(), expected[i].float().abs().mean().item(), result.max().item(), 'finite', torch.isfinite(gu[i]).all().item(), 'sample', gu[i,:8].tolist())
shared = (x.float() @ s1[0].float().t()).bfloat16()
print('SHARED_FINITE', torch.isfinite(gu[8]).all().item(), 'MAX_DELTA', (gu[8].float()-shared.float()).abs().max().item(), 'MEAN', gu[8].float().abs().mean().item(), shared.float().abs().mean().item())
print('packdelta', (packed-x[routes.div(8, rounding_mode='floor')]).abs().max().item())
expected_hidden = __import__('torch.nn.functional',fromlist=['silu']).silu(expected[:,:2048].float()) * expected[:,2048:].float()
print('HIDDEN', (hidden[:8].float()-expected_hidden).abs().max().item())
expected_down = (expected_hidden.bfloat16().unsqueeze(1).float() @ w2[lane_ids].float().transpose(1,2)).squeeze(1)
print('DOWN_MAX', (down[:8].float()-expected_down).abs().max().item(),'finite',torch.isfinite(down[:8]).all().item())
shared_hidden = __import__('torch.nn.functional',fromlist=['silu']).silu(shared[:,:2048].float()) * shared[:,2048:].float()
sd = shared_hidden.bfloat16().float() @ s2[0].float().t()
print('SHARED_DOWN_MAX', (down[8].float()-sd).abs().max().item(),'finite',torch.isfinite(down[8]).all().item())
expect = (expected_down.float().sum(0)+sd.float()).bfloat16()
print('OUTPUT_ONE_WEIGHT', (debug_output.float()-expect.float()).abs().max().item(),(debug_output.float()-expect.float()).abs().mean().item(),flush=True)
gu2 = mod.debug_stages(x, routes, counts, w1, w2, s1, s2)[1]
print('REPLAY_DELTA', (gu2.float()-gu.float()).abs().max().item(), (gu2.float()-gu.float()).abs().mean().item())
gu3 = mod.debug_stages(x, routes, counts, w1, w2, s1, s2)[1]
print('REPLAY_DELTA2', (gu3.float()-gu2.float()).abs().max().item(), (gu3.float()-gu2.float()).abs().mean().item())
print('gu sample', gu2[0,64:80].tolist(), gu3[0,64:80].tolist())
