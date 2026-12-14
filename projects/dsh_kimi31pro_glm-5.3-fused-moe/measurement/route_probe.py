"""Actual R3 packed block output versus each selected expert formula."""
import importlib.util, sys, torch
import torch.nn.functional as F
sys.path.insert(0, '/kb/bench/problems-rtxpro6000/01_glm52_fused_moe')
import reference
state = torch.load('/kb/work/reference_dev_9981.pt', map_location='cuda', weights_only=True)
spec = importlib.util.spec_from_file_location('candidate', '/kb/work/r3/solution.py')
sol = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sol)
model = sol.Model(*reference.get_init_inputs()).cuda().eval()
model.load_state_dict(state)
model._prepare()
reference.T = 1
torch.manual_seed(42)
x, ids, w = [a.cuda() for a in reference.get_inputs()]
flat = ids.reshape(-1)
order = torch.argsort(flat)
active = torch.unique(flat)
counts_all = torch.bincount(flat, minlength=256).to(torch.int32)
counts = counts_all[active]
lanes = 16
tiles = (counts + lanes - 1) // lanes
block_start = (torch.cumsum(tiles, 0) - tiles).to(torch.int32)
n_blocks = int(block_start[-1] + tiles[-1])
owners = torch.repeat_interleave(torch.arange(active.size(0), device=x.device, dtype=torch.int32), tiles)
pos = block_start[owners] * lanes
mps = counts[owners]
offsets = (torch.cumsum(counts, 0) - counts).to(torch.int64)
packed = torch.empty(n_blocks, lanes, 4096, device='cuda', dtype=torch.bfloat16)
sol._ext.pack(x, order, offsets, owners, pos, mps, packed, 8)
gu = torch.bmm(packed.float(), model._w1[active[owners]].float())
print('active', active.tolist(), 'order', order.tolist(), 'counts', counts.tolist(), 'owners', owners.tolist(), flush=True)
for slot in range(len(active)):
    raw_expert = int(active[owners[slot]])
    direct = (x.float() @ model._w1[raw_expert].float())[0]
    diff = (gu[slot, 0] - direct).abs().max().item()
    packed_diff = (packed[slot, 0].float() - x[0].float()).abs().max().item()
    print(f'slot={slot} expert={raw_expert} pack_diff={packed_diff} gu_diff={diff}', flush=True)
    print('actual_gu', gu[slot, 0, :4].tolist(), 'direct', direct[:4].tolist(), flush=True)
hidden = torch.empty_like(gu[..., :2048])
sol._ext.swiglu(gu, hidden)
down = torch.bmm(hidden, model._w2[active[owners]].float())
for slot in range(len(active)):
    e = int(active[owners[slot]])
    direct = (F.silu((x.float() @ model._w1[e].float())[:, :2048]) * (x.float() @ model._w1[e].float())[:, 2048:]) @ model._w2[e].float()
    print(f'down slot={slot} error={float((down[slot, 0] - direct).abs().max())}', flush=True)
accum = torch.zeros((1, 4096), device='cuda')
sol._ext.scatter(down, order, offsets, owners, pos, mps, w, accum, 8)
manual = torch.zeros_like(accum)
for k, raw_e in enumerate(flat.tolist()):
    gu_ref = x.float() @ model._w1[raw_e].float()
    h_ref = F.silu(gu_ref[:, :2048]) * gu_ref[:, 2048:]
    manual += h_ref @ model._w2[raw_e].float() * w.reshape(-1)[k].float()
print('scatter_difference', (accum - manual).abs().max().item(), flush=True)
print('accum_first', accum[0, :8].tolist(), 'manual_first', manual[0, :8].tolist(), flush=True)
