"""Minimal isolated grouped BF16 GEMM test on the assigned GPU."""
import torch, time
E, H, I = 256, 4096, 2048
w1 = torch.empty(E, H, 2 * I, device='cuda', dtype=torch.bfloat16).normal_()
w2 = torch.empty(E, I, H, device='cuda', dtype=torch.bfloat16).normal_()
for m in [16, 64, 128, 158, 192, 256, 384]:
    try:
        x = torch.randn(E, m, H, device='cuda', dtype=torch.bfloat16)
        gu = torch.bmm(x, w1)
        h = torch.nn.functional.silu(gu[..., :I]) * gu[..., I:]
        dc_gu = torch.cuda.device_count()
        down = torch.bmm(h, w2)
        torch.cuda.synchronize()
        print('M', m, 'success', 'gu', tuple(gu.shape), 'down', tuple(down.shape), flush=True)
        del x, gu, h, down
    except Exception as e:
        print('M', m, 'ERROR', repr(e), flush=True)
        break
